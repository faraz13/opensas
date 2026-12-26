/* A workbook relationship whose Target starts with "/" is relative to the
   package root. openpyxl writes this form. Invented data. */
proc import datafile="tests/corpus/includes/import_absolute_target.xlsx" out=colors dbms=xlsx replace;
  sheet="Colors";
  getnames=yes;
run;
proc print data=colors noobs;
run;
