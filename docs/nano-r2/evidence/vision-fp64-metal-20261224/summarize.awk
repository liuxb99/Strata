# Reproduce all row comparisons from raw fixture log, no GPU invocation.
function val(p, i){for(i=1;i<=NF;i++)if(index($i,p"=")==1){split($i,z,"=");return z[2]}}
function save(n,r,kind){a[kind,n,r,1]=val("rmse");a[kind,n,r,2]=val("max_abs");a[kind,n,r,3]=val("max_rel");a[kind,n,r,4]=val("max_ulp");a[kind,n,r,5]=val("cosine")}
function compare_row(n,r,kind,    key,b,w){key=kind SUBSEP n SUBSEP r SUBSEP 1;if(!(key in a)){print "missing A" > "/dev/stderr";exit 2}; b=val("rmse");w=(a[kind,n,r,1]+0<b+0?"CPU_softmax":b+0<a[kind,n,r,1]+0?"GPU_softmax":"equal");printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",kind,n,r,a[kind,n,r,1],b,w,a[kind,n,r,2],val("max_abs"),a[kind,n,r,3],val("max_rel"),a[kind,n,r,4],val("max_ulp"),a[kind,n,r,5],val("cosine"); count[kind]++}
BEGIN{print "scope\tN\trow\tCPU_RMSE\tGPU_RMSE\tcloser_to_FP64\tCPU_max_abs\tGPU_max_abs\tCPU_max_rel\tGPU_max_rel\tCPU_max_ULP\tGPU_max_ULP\tCPU_cos\tGPU_cos"}
$1=="DIRECT_CPU" && $2~/^row=/ {save(val("N"),val("row"),"direct")}
$1=="DIRECT_GPU" && $2~/^row=/ {compare_row(val("N"),val("row"),"direct")}
$1~/^FULL_ROW_/ && $2=="A" {save(val("N"),substr($1,10),"full")}
$1~/^FULL_ROW_/ && $2=="B" {compare_row(val("N"),substr($1,10),"full")}
END{if(count["direct"]!=81||count["full"]!=18){print "wrong row counts" > "/dev/stderr";exit 3}}
