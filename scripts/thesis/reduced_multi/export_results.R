suppressPackageStartupMessages(library(jsonlite))
args<-commandArgs(trailingOnly=TRUE)
if(length(args)!=1)stop('Usage: Rscript export_results.R WORK_DIR')
root<-normalizePath(args[1],mustWork=TRUE)
manifest<-fromJSON(file.path(root,'manifest.json'),simplifyVector=FALSE)
for(method in c('edgeR','limma')){
  out<-list()
  times<-list()
  missing<-character()
  for(i in seq_along(manifest)){
    target<-manifest[[i]]$target
    filename<-file.path(root,method,sprintf('target_%04d.rds',i))
    if(!file.exists(filename)) {missing<-c(missing,target); next}
    res<-readRDS(filename)
    if(!identical(res$target,target))stop(paste('Result target mismatch',filename))
    out[[target]]<-as.character(res$signature)
    times[[target]]<-list(seconds=res$seconds,n_genes=res$n_genes,n_significant=length(res$signature),covariates=res$covariates)
  }
  write_json(out,file.path(root,paste0(method,'_signatures.json')),auto_unbox=TRUE,pretty=TRUE,null='null')
  write_json(times,file.path(root,paste0(method,'_diagnostics.json')),auto_unbox=TRUE,pretty=TRUE,null='null')
  cat(sprintf('[EXPORT] %s done=%d/%d missing=%d\n',method,length(out),length(manifest),length(missing)))
  if(length(missing))cat('Missing:',paste(head(missing,20),collapse=', '),'\n')
}
