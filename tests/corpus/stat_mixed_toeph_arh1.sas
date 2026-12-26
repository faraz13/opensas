/* PROC MIXED REPEATED TYPE=TOEPH and TYPE=ARH(1) with DDFM=KR. Data: Pothoff
   and Roy (1964), with four invented dropouts. The -2 restricted log
   likelihood and the least squares means equal those of mmrm 0.3.19
   (cov_struct "toeph" and "ar1h"). */
data wide;
  input person sex $ y1-y4;
  datalines;
1 F 21.0 20.0 21.5 23.0
2 F 21.0 21.5 24.0 25.5
3 F 20.5 24.0 24.5 26.0
4 F 23.5 24.5 25.0 26.5
5 F 21.5 23.0 22.5 23.5
6 F 20.0 21.0 21.0 22.5
7 F 21.5 22.5 23.0 25.0
8 F 23.0 23.0 23.5 24.0
9 F 20.0 21.0 22.0 21.5
10 F 16.5 19.0 19.0 19.5
11 F 24.5 25.0 28.0 28.0
12 M 26.0 25.0 29.0 31.0
13 M 21.5 22.5 23.0 26.5
14 M 23.0 22.5 24.0 27.5
15 M 25.5 27.5 26.5 27.0
16 M 20.0 23.5 22.5 26.0
17 M 24.5 25.5 27.0 28.5
18 M 22.0 22.0 24.5 26.5
19 M 24.0 21.5 24.5 25.5
20 M 23.0 20.5 31.0 26.0
21 M 27.5 28.0 31.0 31.5
22 M 23.0 23.0 23.5 25.0
23 M 21.5 23.5 24.0 28.0
24 M 17.0 24.5 26.0 29.5
25 M 22.5 25.5 25.5 26.0
26 M 23.0 24.5 26.0 30.0
27 M 22.0 21.5 23.5 25.0
;
run;
data growth;
  set wide;
  array values {4} y1-y4;
  do visit = 1 to 4;
    y = values{visit};
    /* Invented dropouts */
    if not ((person in (3 16) and visit = 4) or (person in (8 23) and visit >= 3)) then output;
  end;
  keep person sex visit y;
run;
ods exclude all;
%macro fit(type);
  ods output LSMeans=means FitStatistics=statistics;
  proc mixed data=growth method=reml convh=1e-12;
    class person sex(ref='F') visit;
    model y = sex visit sex*visit / ddfm=kr;
    repeated visit / subject=person type=&type;
    lsmeans sex*visit / om;
  run;
  data _null_;
    set statistics;
    if _n_ = 1 then put "&type " value 10.4;
  run;
  data _null_;
    set means;
    put sex visit estimate 9.4;
  run;
%mend fit;
%fit(toeph)
%fit(arh(1))
