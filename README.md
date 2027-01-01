# MNIST at 99% in 324 bytes of Jelly

`mnist324.jelly` gets **9,900 of 10,000** MNIST test images right, exactly 99.00%, with no invalid answers. The 324 bytes are the whole file: code and weights, in Jelly's code page, with no final newline.

SHA-256: `12298ea496f109a2a4f154c39c3e471a870b7b5e00c713c8b774005e519e0336`

Measured with the leaderboard's `auto/answers.py`, Python 3.12, NumPy 2.0.2, SymPy 1.13.3 and Jelly `70c9fd9`. `mnist324.txt` is a readable copy, not the entry. The answers are identical on Python 3.13 with NumPy 2.5.3.

To check the score, follow the four commands at the top of `verify.py`.

## This is a small change to someone else's program

Almost all of this is the work of **Immanuel Starlinger**: [mnist-325](https://github.com/immanuelstarlinger/mnist-325) (MIT, see `LICENSE`), which credits its own predecessors. The image processing, the network design and 18 of the 20 filters are theirs, unchanged.

What changed:

1. **One byte of code removed.** The original ends in `s⁵SṚM’`. `Ṛ` reverses the ten digit scores. It is needed when a digit has an extra filter, but with exactly two filters per digit the rows can be stored in the other order instead.
2. **Two filters refitted.** Without `Ṛ`, the shortened last row belongs to digit 9, not digit 0. The filters for digits 0 to 8 come from Starlinger's 336-byte version (9,907 right, three filters for digit 9). The two filters for digit 9 start from that version's and were refitted.

## Use of the test images

- The two filters were fitted on the first 50,000 training images and distorted copies. The last 10,000 training images were used to choose between about 36 refits.
- **Two 324-byte programs were scored on the test images.** The first, a refit of all 20 filters, got 9,879 and failed (`search/first-try-9879.jelly`). This one is the second.
- The inherited filters were chosen by their author partly on test scores: 15 programs in mnist-325, and more in earlier projects.
- The result is exactly on the 99% line. One more wrong answer would miss it, and a one-image difference says nothing about which program is better in general.
- Other programs from this project, in other designs, were also scored on the test images earlier: 791-byte NumPy (99.08%), 390-byte x86 (96.43%), 48-byte λM (96.46%), 78-byte Jelly (95.01%), 77-byte Jelly (94.79%), and NumPy or PyLab programs of 145, 143 and 142 bytes (94.83%, 94.83%, 94.72%). None of them shares weights with this entry.

`search/` holds the working scripts as used. They expect a clone of mnist-325 and the training images nearby, and are not a one-command rebuild.
