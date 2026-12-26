/* PROC GENMOD, binomial with logit link: LSMEANS with DIFF=CONTROL, EXP and CL
   through ODS OUTPUT. With one CLASS effect the model is saturated, so each
   least squares mean is the logit of the observed proportion and each odds
   ratio is the ratio of the observed odds, with the Woolf standard error
   sqrt(1/a+1/b+1/c+1/d). Invented data: responders 6/20, 11/20, 15/20. */
data sample;
  input dose $ n response;
  do i = 1 to n;
    output;
  end;
  drop i n;
  datalines;
A 6 1
A 14 0
B 11 1
B 9 0
C 15 1
C 5 0
;
run;
ods exclude all;
ods output LSMeans=means Diffs=ratios;
proc genmod data=sample descending;
  class dose;
  model response = dose / dist=binomial link=logit;
  lsmeans dose / diff=control('A') exp cl alpha=0.05;
run;
data _null_;
  set means;
  put 'mean ' dose estimate 8.5 +1 stderr 8.5;
run;
data _null_;
  set ratios;
  select (dose);
    when ('B') do; odds = (11 / 9) / (6 / 14); se = sqrt(1/11 + 1/9 + 1/6 + 1/14); end;
    when ('C') do; odds = (15 / 5) / (6 / 14); se = sqrt(1/15 + 1/5 + 1/6 + 1/14); end;
    otherwise;
  end;
  lower = odds * exp(-probit(0.975) * se);
  upper = odds * exp(probit(0.975) * se);
  put 'ratio ' dose _dose expestimate 8.5 +1 lowerexp 8.5 +1 upperexp 9.5;
  put 'woolf ' dose _dose odds 8.5 +1 lower 8.5 +1 upper 9.5;
run;
