# MNIST at 95% in 76 bytes of Jelly

`mnist76.jelly` gets **9,518 of 10,000** MNIST test images right (95.18%), with no invalid answers. 76 bytes is the whole file in Jelly's code page, with no final newline.

SHA-256: `5a9231778f092c65e11beebfdcacdf17d5f86e06fa119da95ecceeb59ca909b4`

Measured with the leaderboard's `auto/answers.py`, Python 3.12, NumPy 2.0.2, SymPy 1.13.3 and Jelly `70c9fd9`. To check it, follow the steps in [`../verify.py`](../verify.py) and end with `python verify.py jellylanguage jelly76/mnist76.jelly`.

## This is kanishkpaul's program with one weight changed

The program is [`mnist76.jelly` from mnistiny](https://github.com/kanishkpaul/mnistiny/tree/main/programs/jelly) by **Kanishk Paul** (MIT, see `LICENSE`). **286 of its 287 one-bit weights and all of its code are his.** I set one weight to zero: feature 7 of digit 1.

- **His original scores higher on the test images: 9,521 against 9,518.** The change gets 20 more training images right (56,517 against 56,497), but it did not help on the test.
- His repository credits the structure to MancerAI and AngadBasandrai, the extra weight bit to morshalevz, and the gradient and sine idea to SolsticeEm73365.

## Use of the test images

- The change was chosen on the 60,000 training images only. This file was scored on the test images once, after it was fixed.
- The inherited weights were fitted on training images by their author, who then **picked the file by test score, as the best of 99 different 76-byte files**. His README says so, and adds that picked by training score alone, 76 bytes gets 94.77%. That luck carries over to this file.
