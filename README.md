# MNIST at 99% in 319 bytes of Jelly

| File | Bytes | MNIST test | SHA-256 |
| --- | ---: | ---: | --- |
| **[`mnist319.jelly`](mnist319.jelly)** | **319** | **9,900 of 10,000 = 99.00%** | `16e05a06e74820ae6ed20f6766218666768fd94f4da7973ebca633190721dc14` |
| [`mnist323.jelly`](mnist323.jelly) | 323 | 9,902 of 10,000 = 99.02% | `2431ac8d13dbde6dff025b885e2c32d53de9efff8ce3be37e7839c479a1b2210` |
| [`mnist324.jelly`](mnist324.jelly) | 324 | 9,900 of 10,000 = 99.00% | `12298ea496f109a2a4f154c39c3e471a870b7b5e00c713c8b774005e519e0336` |

None gives an invalid answer. The bytes are the whole file, code and weights, in Jelly's code page, with no final newline. Scores were measured with the leaderboard's `auto/answers.py`, Python 3.12, NumPy 2.0.2, SymPy 1.13.3 and Jelly `70c9fd9`. The `.txt` files are readable copies, not the entries.

To check a score, follow the four commands at the top of `verify.py`.

## This is a small change to someone else's program

Almost all of this is the work of **Immanuel Starlinger**: [mnist-325](https://github.com/immanuelstarlinger/mnist-325) (MIT, see `LICENSE`), which credits its own predecessors. The image processing, the network design and 18 of the 20 filters are theirs, unchanged.

What changed:

1. **One byte of code removed.** The original ends in `s⁵SṚM’`. `Ṛ` reverses the ten digit scores. It is needed when a digit has an extra filter, but with exactly two filters per digit the rows can be stored in the other order instead.
2. **Two filters refitted.** Without `Ṛ`, the shortened last row belongs to digit 9, not digit 0. The filters for digits 0 to 8 come from Starlinger's 336-byte version (9,907 right, three filters for digit 9). The two filters for digit 9 start from that version's and were refitted.
3. **319 and 323 bytes: a shorter last row.** The last filter leaves out 52 signs (319 bytes) or 21 signs (323 bytes) instead of 13. In both files the two filters for digit 9 were fitted to the answers of two larger convolutional networks, trained on the same training images, instead of to the plain labels.

## Use of the training and test images

- The filters, and the two larger networks, were fitted on the first 50,000 training images and distorted copies. The last 10,000 training images were used to choose between refits: about 36 for 324 bytes, 24 for 323 bytes and 24 at smaller sizes, 7 of them at 319 bytes.
- **Five programs of this design were scored on the test images**, each locked first: a 324-byte refit of all 20 filters (9,879, failed, `search/first-try-9879.jelly`), `mnist324.jelly` (9,900), `mnist323.jelly` (9,902) and `mnist319.jelly` (9,900). The last two were the only programs scored at their sizes. After those, a 314-byte version with a single filter for digit 9 got 9,888 and failed (`search/failed-314-9888.jelly`).
- The inherited filters were chosen by their author partly on test scores: 15 programs in mnist-325, and more in earlier projects.
- All of these scores are close to the 99% line, and two are exactly on it. A difference of a few images says nothing about which program is better in general.
- Other programs from this project, in other designs, were also scored on the test images earlier: 791-byte NumPy (99.08%), 390-byte x86 (96.43%), 48-byte λM (96.46%), 78-byte Jelly (95.01%), 77-byte Jelly (94.79%), and NumPy or PyLab programs of 145, 143 and 142 bytes (94.83%, 94.83%, 94.72%). None of them shares weights with these entries. A 76-byte Jelly program, [kanishkpaul's](https://github.com/kanishkpaul/mnistiny) with one weight changed, got 95.18%; it is in [`jelly76/`](jelly76).

`search/` holds the working scripts as used. They expect a clone of mnist-325 and the training images nearby, and are not a one-command rebuild.
