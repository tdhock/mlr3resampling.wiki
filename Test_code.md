# simple regression problem

```r
N <- 80
library(data.table)
set.seed(1)
reg.dt <- data.table(
  x=runif(N, -2, 2),
  person=factor(rep(c("Alice","Bob"), each=0.5*N)))
reg.pattern.list <- list(
  easy=function(x, person)x^2,
  impossible=function(x, person)(x^2)*(-1)^as.integer(person))
SOAK <- mlr3resampling::ResamplingSameOtherSizesCV$new()
reg.task.list <- list()
for(pattern in names(reg.pattern.list)){
  f <- reg.pattern.list[[pattern]]
  task.dt <- data.table(reg.dt)[
  , y := f(x,person)+rnorm(N, sd=0.5)
  ][]
  task.obj <- mlr3::TaskRegr$new(
    pattern, task.dt, target="y")
  task.obj$col_roles$feature <- "x"
  task.obj$col_roles$stratum <- "person"
  task.obj$col_roles$subset <- "person"
  reg.task.list[[pattern]] <- task.obj
}
reg.learner.list <- list(
  featureless=mlr3::LearnerRegrFeatureless$new())
if(requireNamespace("rpart")){
  reg.learner.list$rpart <- mlr3::LearnerRegrRpart$new()
}
msr_list <- mlr3::msrs(c("regr.rmse", "regr.mae"))
base.dir = "/scratch/tdhock"

## option 1 proj funs.
pkg.proj.dir <- file.path(base.dir, "mlr3test")
unlink(pkg.proj.dir, recursive = TRUE)
mlr3resampling::proj_grid(
  pkg.proj.dir,
  reg.task.list,
  reg.learner.list,
  SOAK,
  score_args=msr_list)
mlr3resampling::proj_submit(pkg.proj.dir)
str(mlr3resampling::proj_fread(pkg.proj.dir))

## option 1a login node
mlr3resampling::proj_compute_all(pkg.proj.dir)

## option 2 batchmark
reg.dir <- file.path(base.dir, "mlr3testreg")
unlink(reg.dir, recursive = TRUE)
reg = batchtools::makeExperimentRegistry(file.dir = reg.dir)
bgrid <- mlr3::benchmark_grid(reg.task.list, reg.learner.list, SOAK)
mlr3batchmark::batchmark(bgrid)
job.table <- batchtools::getJobTable(reg=reg)
chunks <- data.frame(job.table, chunk=1)
batchtools::submitJobs(chunks, resources=list(
  walltime = 60*60,#seconds
  memory = 2000,#megabytes per cpu
  ncpus=1,  #>1 for multicore/parallel jobs.
  ntasks=1, #>1 for MPI jobs.
  chunks.as.arrayjobs=TRUE), reg=reg)
batchtools::getStatus(reg=reg)
jobs.after <- batchtools::getJobTable(reg=reg)
table(jobs.after$error)
ids <- jobs.after[is.na(error), job.id]
bench.result <- mlr3batchmark::reduceResultsBatchmark(ids, reg = reg)
bench.result$score(msr_list)
```