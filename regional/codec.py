"""Decode the cached GCS native Blosc-v1 byte shuffled lz4 chunks without using extra software beyond liblz4."""
import ctypes as c,ctypes.util as cu
import numpy as np,struct
lib=c.CDLL(cu.find_library('lz4') or '/opt/homebrew/lib/liblz4.dylib')
dec=lib.LZ4_decompress_safe
dec.restype=c.c_int;dec.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_int]
def head(b):
 v,v2,fl,t,n,s,z=struct.unpack_from('<4B3I',b)
 assert v==2 and v2==1 and fl in (33,49,35,51) and t in [4,8],(v,v2,fl,t,n,s,z)
 offs=np.frombuffer(b,'<u4',(n+s-1)//s,16).astype('int64') if not fl&2 else np.array([16])
 return n,s,z,t,fl,offs
def block(b,n,t,f):
 a=np.empty(n,np.uint8);m=t if f==33 and n>=128*t else 1
 size=n//m;o=0
 for i in range(m):
  l=struct.unpack_from('<I',b,o)[0];o+=4
  if l==size:a[i*size:(i+1)*size]=np.frombuffer(b,np.uint8,l,o)
  else:assert dec(bytes(b[o:o+l]),a.ctypes.data+i*size,l,size)==size,(len(b),l,n,t,f)
  o+=l
 assert o==len(b),(o,len(b),f)
 return np.ascontiguousarray(a.reshape(t,-1).T)
def decode(b,dt):
 n,s,z,t,fl,offs=head(b)
 assert len(b)==z
 if fl&2:return np.frombuffer(b,dt,offset=16)
 assert min(offs)==16+len(offs)*4
 ends=dict(zip(sorted(offs),sorted(offs)[1:]+[z]))
 return np.concatenate([block(memoryview(b)[k:ends[k]],min(s,n-i*s),t,fl).ravel().view(dt) for i,k in enumerate(offs)])
