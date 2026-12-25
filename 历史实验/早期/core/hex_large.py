"""Additional corner-only 3D reference. Budget based on measured LU fill at m=25."""
from fem import *
import psutil
if __name__=='__main__':
    rows=[direct((25,)*3,False)]
    estimate=rows[0]['nnz_LU']*(32/24)**4.5*24+850000000
    free=psutil.virtual_memory().available
    print(estimate,free)
    if estimate<free*.7: rows.append(direct((33,)*3,False))
    else: rows.append(dict(shape='33x33x33',n=98304,status='resource_limit',estimate=estimate,free=free))
    metrics('core','Hex_large',rows)
