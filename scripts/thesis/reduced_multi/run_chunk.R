suppressPackageStartupMessages({library(edgeR); library(limma); library(jsonlite)})
args <- commandArgs(trailingOnly=TRUE)
if (length(args)!=3) stop('Usage: Rscript run_chunk.R WORK_DIR CHUNK_ID CHUNK_SIZE')
root <- normalizePath(args[1],mustWork=TRUE)
chunk <- as.integer(args[2]); size <- as.integer(args[3])
if(is.na(chunk)||is.na(size)||chunk<0||size<1)stop('Invalid chunk or size')
manifest <- fromJSON(file.path(root,'manifest.json'), simplifyVector=FALSE)
settings <- fromJSON(file.path(root,'settings.json'))
X <- read.csv(file.path(root,'alterations_clean.csv'),row.names=1,check.names=FALSE)
Y <- read.csv(file.path(root,'counts_samples_by_genes.csv'),row.names=1,check.names=FALSE)
if (!identical(rownames(X),rownames(Y))) stop('Sample alignment mismatch')
counts <- t(as.matrix(Y)); storage.mode(counts)<-'integer'
if(anyNA(counts)||any(counts<0))stop('Invalid counts')
start <- chunk*size+1L; end <- min(length(manifest),start+size-1L)
if (start>length(manifest)) stop('Chunk outside target range')
cat(sprintf('[START] chunk=%d targets=%d..%d n=%d genes=%d\n',chunk,start,end,nrow(X),nrow(counts)))
flush.console()
for (idx in seq.int(start,end)) {
 entry <- manifest[[idx]]
 target <- entry$target
 covars <- unlist(entry$covariates,use.names=FALSE)
 selected <- c(target,covars)
 output_name <- sprintf('target_%04d',idx)
 edge_path <- file.path(root,'edgeR',paste0(output_name,'.rds'))
 limma_path <- file.path(root,'limma',paste0(output_name,'.rds'))
 dir.create(dirname(edge_path),recursive=TRUE,showWarnings=FALSE)
 dir.create(dirname(limma_path),recursive=TRUE,showWarnings=FALSE)
 if(file.exists(edge_path)&&file.exists(limma_path)) {cat('[SKIP] ',idx,' ',target,' complete\n',sep='');next}
 tryCatch({
   design_df <- as.data.frame(X[,selected,drop=FALSE])
   # Safe R coefficient names preserve a position-to-target mapping.
   colnames(design_df)<-paste0('v',seq_along(selected))
   design <- model.matrix(~.,data=design_df)
   if(qr(design)$rank != ncol(design))stop('Rank-deficient design')
   if(nrow(design)<=ncol(design)+2)stop('Too few residual df')
   d <- DGEList(counts=counts)
   d <- calcNormFactors(d,method='TMM')
   keep <- filterByExpr(d,design=design)
   d <- d[keep,,keep.lib.sizes=FALSE]
   if(nrow(d)==0)stop('No retained genes')
   cat(sprintf('[FIT] target=%d/%d %s covars=%d genes=%d\n',idx,length(manifest),target,length(covars),nrow(d)));flush.console()
   # Independent models but SAME samples, predictors, TMM and filtered genes.
   if(!file.exists(edge_path)) {
      t0<-proc.time()[3]
      fit <- glmQLFit(d,design=design,robust=TRUE,legacy=FALSE)
      tst <- glmQLFTest(fit,coef='v1')
      tab <- topTags(tst,n=Inf,sort.by='none',adjust.method='BH')$table
      tab$gene<-rownames(tab)
      result<-list(target=target,covariates=covars,table=tab,signature=tab$gene[!is.na(tab$FDR)&tab$FDR<0.05],n_genes=nrow(d),seconds=unname(proc.time()[3]-t0),method='edgeR',legacy=FALSE)
      tmp<-paste0(edge_path,'.tmp.',Sys.getpid());saveRDS(result,tmp); if(!file.rename(tmp,edge_path))stop('Could not save edgeR output')
      cat(sprintf('[OK] edgeR %s %.1f s sig=%d\n',target,result$seconds,length(result$signature)));flush.console()
   }
   if(!file.exists(limma_path)) {
      t0<-proc.time()[3]
      v<-voom(d,design=design,plot=FALSE)
      fit<-eBayes(lmFit(v,design))
      tab<-topTable(fit,coef='v1',number=Inf,sort.by='none',adjust.method='BH')
      tab$gene<-rownames(tab)
      result<-list(target=target,covariates=covars,table=tab,signature=tab$gene[!is.na(tab$adj.P.Val)&tab$adj.P.Val<0.05],n_genes=nrow(d),seconds=unname(proc.time()[3]-t0),method='limma')
      tmp<-paste0(limma_path,'.tmp.',Sys.getpid());saveRDS(result,tmp);if(!file.rename(tmp,limma_path))stop('Could not save limma output')
      cat(sprintf('[OK] limma %s %.1f s sig=%d\n',target,result$seconds,length(result$signature)));flush.console()
   }
 },error=function(e){
    cat(sprintf('[FAIL] index=%d target=%s error=%s\n',idx,target,conditionMessage(e)));flush.console()
    writeLines(conditionMessage(e),file.path(root,paste0('FAIL_',output_name,'.txt')))
 })
}
cat('[DONE] chunk ',chunk,'\n',sep='')
