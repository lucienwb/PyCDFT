import sys
sys.path.insert(1, '/Users/binwang/Documents/GitHub/PyCDFT/pycdft')
sys.path.insert(1, '/home/binn/Github/PyCDFT/pycdft')
import acdft

file1 = 'Ne.h5'

acdft.eval_acdft(file1, memlimit=1024)
