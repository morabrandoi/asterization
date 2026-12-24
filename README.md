# Asterize

Bold, italic, underlined, **asterized**: a font modifier that turns any font into letters drawn by gravity.

Free-floating pens drift through space among moving masses. For a moment, seen from straight on, their trails line up into words. Then they scatter.

```bash
make setup                                   # needs Python 3.11 to 3.14
make view                                    # open the site at http://localhost:8741
.venv/bin/python -m asterize some-font.ttf   # asterize a font from the command line; it then ships with the site
```

## The site

Everything runs in the browser. There is no server side, and fonts never leave the computer.

- **Home** (`index.html`). A demo of itself, with a switch.
  - *Full*: the whole page is one recorded simulation, every body pulling on every other from the first moment to the last. Scrolling pans down it and moves its time, both ways, and `t` in the corner says where you are. The two things outside it are the picture of the solver at work, and any word you type yourself. `viewer/world.js` plays the recording; there is one for wide windows and one for phones.
  - *On*: every line is drawn by its own gravity. `viewer/home.js` finds each line where the browser laid it out and draws over it.
  - *Off*: an ordinary page in the same typeface.

  The text can always be selected, followed and read aloud. Without WebGL 2 the page is simply the ordinary one.
- **Discovery** (`discovery.html`). How this came to work: masses as control points, the optimizer, solving time against word length, dead ends. Its figures run the real engine.
- **The app** (`app.html`) has the three tools below.

`viewer/demo.json` holds the recorded solve and the one-gravity word those pages show. `node tools/demo.mjs` makes it again in under a minute.

### The page in one gravity

`viewer/world-wide.bin` and `world-tall.bin` are recordings of 899 letters and about 16,000 bodies over 49 and 45 units of time. Changing the page's words or layout (`tools/layout.mjs`) means making them again. That needs a Mac with Xcode's command line tools, because the gravity between every pair runs on the graphics chip (`tools/flight.m`):

```bash
cp -R tools/solved work                   # the letters as we solved them
RESUME=1 node tools/world.mjs wide work   # solve what changed, then run it all forward once, unaided, as proof; 5 to 20 minutes
node tools/pack.mjs wide work             # write viewer/world-wide.bin; then the same two for tall
```

If the page needs a letter it has not used before, `node tools/calm.mjs work '0 q'` first finds a version of it that stays predictable in a crowd (typeface 0, letter q).

Letters written at the same moment are strung out in depth, 12 to 20 letter heights apart, which the front view cannot see. Each round flies every body both ways in time from its letter's moment, among all the others as they last flew; then every letter takes a few Levenberg–Marquardt steps against the pull it felt. When a round changes nothing, the separate flights are one motion. A letter that will not settle is moved a little in depth, or given another version of itself. `RESUME=1` carries on from the last round.

- **Write.** Type words and watch them assemble. Drag to look from the side; let go and it swings back to straight on. *Emoji* opens every symbol there is; they work with any font.
- **Read.** Open any Wikipedia article. *Scroll to animate* makes scrolling time: lines gather at the bottom of the screen, hold while you read, and scatter at the top. *Whole page at once* puts every line on one clock with Play and a scrubber. The masses stay in view while you read unless you check *Hide masses while reading*. *One gravity for the whole page* makes every body in the article pull on every other before and after the writing. Links work.
- **Add a font.** Drop in a font file and watch every letter being solved. a to z takes 10 seconds to 2 minutes on a 10-core M5 depending on the font, longer with *Slow motion* on. The result is remembered in that browser. *Download spec* saves the chosen font as the file described below.

Pens and masses start out as identical specks, so nothing gives the words away. Pens take on ink, weight and color only as the reading moment nears, then turn back into specks (`viewer/guise.js`).

Color is distance from the viewer: gold is near, coral is far, and it blends smoothly along each stroke. Links in articles use a pair of blues the same way.

## The rules

- **Nothing is static.** Every body moves, and every body pulls on every other in its gravity.
- **Nothing steers the pens but gravity.** No thrust, no damping, no hidden springs in the saved result.
- **Only the straight-on view is scored.** Depth (z) is free, and the masses use it: each crosses the page just as its pull is needed, then leaves.
- **Nothing is tuned per font or per letter.**

## Who pulls on whom, and when

| Time | Gravity |
| --- | --- |
| Before writing starts | Shared: every body in the sentence pulls on every other |
| While writing (one *writing-time*) | Private: each letter feels only its own masses |
| After | Shared again |

The start of writing is the only state that is solved. Everything earlier is that state run backwards in shared gravity, so flying forward from the distant past really does arrive at the words. This works because the stepping method (leapfrog) is time-reversible. Private gravity is the one concession: solving a whole sentence in one gravity works (see Next) but is not in the app yet. On an article, "shared" means one line of text, usually hundreds of bodies, unless *One gravity for the whole page* is on.

A whole article is a few hundred thousand bodies, far too many to add up pair by pair. `viewer/crowd.js` sorts them into a tree so that a distant clump pulls as one body (Barnes–Hut), which cuts about 340,000 pulls per body to about 500, typically within 3% of the exact answer. The page is split between parallel workers that swap outlines of their bodies at every step. It still runs exactly backwards, because the pull depends only on where the bodies are.

## How it works

1. **Font to strokes** (`asterize/strokes.py`). Thin each glyph to a centre line, join lines that carry straight through a junction, and split at sharp corners. One pen per stroke. Textured fonts such as chalk are softened first.
2. **Strokes to masses** (`asterize/solve.py`). Start with one light mass per ~36° of bend. Springs hold the pens on the strokes while the masses learn to do the job, then the springs are loosened to zero. The final solve is free flight. A letter is accepted only if it also holds at 8x finer time steps. If none does, the stroke that asks most of its pen is shared by two pens, which then need a quarter of the pull, and it tries again.
3. **Playback** (`viewer/sim.js`). The saved font holds each letter's starting positions, velocities and masses, not a recording. The browser simulates it live.

Steps 1 and 2 also exist in JavaScript (`viewer/strokes.js`, `viewer/solver.js`), which is what *Add a font* uses. It is several times faster than the Python version, which also saves `thickness`.

Crowded shapes such as faces have one more step, in the browser solver only (`stack` in `viewer/solver.js`). Heavy masses that swing a pen around a face also drag its eyes off course. So the shape is solved a few pens at a time, the parts are set 8 x-heights apart in depth, where they barely feel each other and the front view cannot tell, and then everything is adjusted together until it holds. The result is still one gravity with every body in it.

A letter looks the same from the front at any depth and any steady drift in depth, so each is given its own (`stance` in `viewer/sim.js`). That is why a word falls apart from the side.

A page of text is wide but flat, so on its own it would start out as a sheet. Two things fill the space around it. Letters on a page drift faster in depth, which the front view cannot show. And each line brings free masses that belong to no letter (`strays`): they appear when writing starts, scattered through a volume as deep as the page is wide with random velocities, and running time backwards finds where they came from. They pull on everything before and after the writing, and only on each other during it.

Units everywhere: x-height = 1, G = 1, writing-time = 1.

## The asterized font file

`<name>.asterized.json` is a complete specification: anyone can redraw the font from it with a few lines of code and no other knowledge of this project. The command line writes it to `fonts/`; the site's *Download spec* button saves the same format.

`rules` spells out the units, the gravity formula, the stepping method and who pulls on whom. `softening` is the constant in that formula and `space` is the width of a space. Then per character:

| Field | Meaning |
| --- | --- |
| `q`, `v`, `m` | Position, velocity and mass of each body when writing starts; pens come first |
| `pens` | How many of those bodies are pens |
| `advance` | Width to the next letter |
| `target` | The centre lines being aimed for, 41 points per stroke |
| `thickness` | The font's own stroke thickness at those points, from the command line only. Not used yet; reads high where strokes merge |
| `fit` | Average and worst distance from the line, in x-heights |

`copyright` and `license` are the original font's own, and carry over to the asterized one.

The site's copies leave out `target`, `thickness` and `fit`, which are not needed to redraw. `python -m asterize.bundle` makes them from `fonts/`: DejaVu Sans goes in the page itself (`viewer/fonts.js`), and every other font is a file in `viewer/fonts/` that loads when someone picks it.

## Fonts and emoji

DejaVu Sans, Caveat (handwriting), EB Garamond (book serif), Grenze Gotisch (blackletter), Oxanium (sci-fi), Pacifico (brush script) and Space Mono (typewriter). Only centre lines are drawn, so fonts were picked for their shapes; two that differ in weight would look the same.

`Emoji` is not on the menu. It lends its faces, cats and symbols to whichever font is chosen. They are DejaVu Sans's own, limited to the ones drawn in outline: a solid shape such as a black star thins to a few spokes. Typing ❤ or ★ gives the outline version.

The six added fonts and the emoji were solved with the browser solver.

## Next

- **Ink width from speed.** A slow pen pools, a fast one thins. Choosing pen speed from `thickness` would let thick-thin fonts come out of the motion itself.
- **Closer to the font.** Letters typically sit within 0.05% of x-height of their centre line, but corners are rounded and strokes stop at centre lines.
- **One gravity all the time, writing included.** Works for the home page (above) and for whole words (`tools/word.mjs`, shown on the Discovery page) but is not in the app yet. Solving a word's letters all together gets slow quickly: 6, 42, 58, 175, 287 and 723 seconds of processor time for 1 to 6 letters (the middle of three runs, except one run of 6), and 7 letters had not finished after 945. Much faster: start from the letters already solved, set them 12 x-heights apart in depth, which the front view cannot see, and re-solve each against the others' moving pull, a few rounds. That joins a 35-letter sentence in 14 seconds. Neighbours need at least 4 x-heights of depth between them; at 0 or 1 it fails.

## Tests

`make test` checks that the stepping reverses, that fonts split into sensible strokes, that the site's own engine draws every saved letter on its line (including when flown forward from the rewound past), that the browser solver turns a plain shape into a letter drawn by gravity alone, that a saved font can be redrawn from its file alone, that solved letters can be joined in one gravity, that every word on the home page has a shape in its typeface, that in the recordings of the whole page every letter lands on its shape and time only moves forward as you scroll down, and that the whole-page gravity agrees with adding up every pair.

DejaVu Sans ships under its own licence (`viewer/fonts/LICENSE_DEJAVU`), and so do the emoji. The other six are under the SIL Open Font License 1.1 (`viewer/fonts/LICENSE_*`), as are the asterized versions of them here. Article text is fetched live from Wikipedia (CC BY-SA 4.0) and is not stored here.
