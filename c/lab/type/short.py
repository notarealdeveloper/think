"""Fixed heads only. Keep the 1 KiB sample selection constant."""
from run import C, collect, macro, np

rows=collect()
y=np.array([row[0] for row in rows])
lib=C.CDLL('./prefix.so')
if not lib.init_prefix(): raise RuntimeError('schema too small')
for name in ['prefix_batch','score_batch']:
    f=getattr(lib,name)
    f.argtypes,f.restype=[C.c_size_t,C.c_void_p,C.c_void_p],None
n=len(y)
x=np.zeros(n,dtype=np.uint64)
out=np.zeros(n,dtype=np.int32)
print('bytes accuracy macro_recall text_macro_recall distinct_prefixes distinct_tokens')
for length in [64,128,256,512,1024]:
    chunks=[row[2][:length] for row in rows]
    data=(C.c_char_p*n)(*chunks)
    lib.prefix_batch(n,data,x.ctypes.data)
    lib.score_batch(n,x.ctypes.data,out.ctypes.data)
    recall=macro(y,out)
    print(f'{length:5} {100*(out==y).mean():8.2f} {100*recall.mean():12.2f} {100*recall[:-2].mean():17.2f} {len(set(chunks)):17} {len(set(x)):15}')
