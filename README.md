# The binary row-addition walk on GL(n,2) mixes in O(n^2) steps

Zenodo: [doi:10.5281/zenodo.25008926](https://doi.org/10.5281/zenodo.25008926) (all versions).

Yitzchak Shmalo

Consider the random walk on GL(n,2) that at each step adds a uniformly chosen row to a different uniformly chosen row. We show that there are absolute constants C, c > 0 such that, for all large n and from every starting matrix, the squared L^2 distance of the density from the uniform density is at most e^(-cn) after ceil(C n^2) steps. Consequently the total variation mixing time is O(n^2), which improves the bound O(n^2 log n) of Ben-Hamou, and the L^2 mixing time is of exact order n^2; for every p in (1, infinity] the L^p distance has a cutoff with window O_p(n), at a location of order n^2 that we do not identify. The total variation mixing time is therefore between order n^2/log n and order n^2. The proof has two parts. The first is an energy estimate for functions of k columns that are orthogonal to all functions of fewer columns, valid for k up to a small multiple of n. The second treats the remaining irreducible representations by induction on n, through restriction to copies of GL(n-1,2).

`main.tex` and [`main.pdf`](main.pdf) are the paper. The scripts in `code/` (`constants.py`, `gl_small.py`, `quadratic_constants.py`, `vk_energy.py`) write the files in `data/`. `constants.py` and `quadratic_constants.py` use exact rational arithmetic and only the Python standard library; `gl_small.py` and `vk_energy.py` need NumPy and SciPy. Each remark in the paper that quotes a number names the script behind it.
