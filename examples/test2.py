import sys
sys.path.insert(1, '/Users/binwang/Documents/GitHub/PyCDFT/pycdft')
sys.path.insert(1, '/home/binn/Github/PyCDFT/pycdft')
import acdft

filename1 = 'molecule_cp.h5'

acdft.eval_acdft(filename1, memlimit=1024)
