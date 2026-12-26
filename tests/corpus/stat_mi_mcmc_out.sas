/* PROC MI with MCMC, OUT= and OUTEST=. The draws are not those of SAS (logged
   as a WARNING), so only properties that hold for every random stream are
   printed. Invented data. */
data sizes;
  call streaminit(5);
  do id = 1 to 60;
    height = 100 + 10 * rand('normal');
    weight = 20 + 0.5 * height + 2 * rand('normal');
    absent = mod(id, 4) = 0;
    if absent then weight = .;
    output;
  end;
run;
proc mi data=sizes seed=42 nimpute=20 out=imputed noprint;
  mcmc chain=single nbiter=200 niter=50 outest=parameters;
  var height weight;
run;
proc sort data=imputed out=check;
  by id _imputation_;
run;
data _null_;
  merge check sizes(keep=id height weight rename=(height=h weight=w)) end=last;
  by id;
  records + 1;
  changed + (height ne h or (w ne . and weight ne w));
  empty + missing(weight);
  /* An imputed value lies near the regression line of the observed values */
  far + (absent and abs(weight - (20 + 0.5 * height)) > 12);
  if last then put records= changed= empty= far=;
run;
proc sql;
  select count(distinct _imputation_) as imputations, count(*) as rows, sum(_type_ = 'PARM') as means, sum(_type_ = 'COV') as covariances
    from parameters;
quit;
/* TYPE=COV input of PROC REG from the drawn parameters */
data moments(type=cov);
  set parameters;
  by _imputation_;
  if _type_ = 'PARM' then _type_ = 'MEAN';
  output;
  if last._imputation_ then do;
    _type_ = 'N';
    _name_ = ' ';
    height = 60;
    weight = 60;
    output;
  end;
run;
proc reg data=moments(type=cov) outest=effects noprint;
  by _imputation_;
  model weight = height;
run;
quit;
data _null_;
  merge effects(keep=_imputation_ height rename=(height=slope))
        parameters(where=(_name_ = 'height') keep=_imputation_ _name_ height weight) end=last;
  by _imputation_;
  wrong + (abs(slope - weight / height) > 1e-8);
  if last then put wrong=;
run;
