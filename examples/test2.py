import sys
sys.path.insert(1, '/Users/binwang/Documents/GitHub/PyCDFT/pycdft')
sys.path.insert(1, '/home/binn/Github/PyCDFT/pycdft')
import acdft

filename = 'molecule.h5'

acdft.eval_acdft(filename, memlimit=512)
