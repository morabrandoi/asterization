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

- **Home** (`index.html`). A demo of itself: the whole page is one recorded simulation. Every body pulls on every other until its writing starts. From then on a letter is on its own, for good: it is written, it is read, and it drifts apart under its own gravity. Its line keeps a clock of its own, which slows to a crawl while you read and picks up again before the letters leave (`viewer/pace.js`). Scrolling pans down it and moves its time, both ways, and `t` in the corner says where you are. The opening scrolls by itself from t = 0 until the title is up; any scrolling takes over. If the title has been there for three seconds, `scroll ⇓` shows up below it: those pens wrote it along with the title, looking like any other speck, and only then take on a pen's color, width and ink. The three things outside it are the picture of the solver at work, the hand that shows the page can be dragged, and any word you type yourself. `viewer/world.js` plays the recording; there is one for wide windows and one for phones. The text can be selected, followed and read aloud. Where the simulation cannot run (no WebGL 2, or the recording does not load), the page says the same in ordinary type. Typing `debug` brings up a menu of parameters to try while the page runs (when lines slow down and let go, how pens and masses change color and grow tails, how the page eases), and a choice of view with or without perspective.
- **Discovery** (`discovery.html`). How this came to work: masses as control points, the optimizer, solving time against word length, dead ends. Its figures run the real engine.
- **The app** (`app.html`) has the three tools below.

`viewer/demo.json` holds the recorded solve and the one-gravity word those pages show. `node tools/demo.mjs` makes it again in under a minute.

### The page as one simulation

`viewer/world-wide.bin` and `world-tall.bin` are recordings of 900 letters and about 14,000 bodies over 62 and 59 units of time, the first 10 before the page opens. Changing the page's words or layout (`tools/layout.mjs`) means making them again. That needs a Mac with Xcode's command line tools, because the gravity between every pair runs on the graphics chip (`tools/flight.m`):

```bash
node tools/world.mjs wide work   # run it backwards to where everything starts, then forward once, unaided; about 25 seconds
node tools/pack.mjs wide work    # write viewer/world-wide.bin; then the same two for tall
```

While a letter is on its own it has its own gravity, the one its font was solved with, and how slowly its clock runs changes nothing in it. So the parameters can be tried without recording again: paths are kept by each line's own clock. Until then the letters that are on their way are shown a little earlier or later than the simulation had them. Typing "debug" on the home page brings them up: graphs of points and easings for what happens over time (`viewer/tune.js`, `viewer/curve.js`, `viewer/ease.js`), sliders for the rest. Clicking a curve adds a point to it, and clicking its name shows it by itself. Timing that needs the title to come from longer ago than was recorded carries it straight back from where the recording starts, since that far out hardly anything pulls on it. In the opening there are about 1,700 more bodies, most of them in whirls: a heavy middle, with specks going round it in a plane of its own and its own way round. The big ones have arms, with smaller whirls riding in them. They hold together by their own weight until the title has gone by, at t = 13. Each body pulls on everybody up to the moment it is known at and on nobody after that, as a letter does when its writing starts. Most whirls are far in front of the page or behind it, which looks the same from the front, because close to the title's masses they would be stretched into one big swirl. The title's own masses are 3.3 times as heavy as its size asks for. Everything that is so much heavier runs through the same paths 1.8 times as fast, and that is how fast the title is written on the page. How many whirls there are, how wide, and how fast they turn is `SKY` in `tools/world.mjs`; then record again. To make new timing the real one, put it in `SET` in `viewer/pace.js` and record again. The title is readable at `titleRead`, and the rest of the page follows from that. Before its writing starts a letter is in one gravity with every body on the page that is not being written yet.

That gravity is as strong as a letter's own, and only softer up close. The specks that fill the sky feel everybody. Each is put on the page at a moment of its own, and pulls on everybody until then and on nobody after, or letters written later would miss their places. Nobody comes back from being written, so at any moment where everybody still out there has to arrive is known. The page is run backwards from its end, each letter joining as its writing starts, and that one run gives where everything was at the start. Every step adds whole multiples of a tiny length and speed, so running forward again undoes it to the last bit. What is recorded is that single run forward. When letters did come back after they were read, finding the start took rounds of guessing, which stalled at three tenths of this strength. [HISTORY.md](HISTORY.md) has that and everything else we tried.

- **Write.** Type words and watch them assemble. Drag to turn them, as far round as you like; let go and they swing back to straight on, the short way. *Emoji* opens every symbol there is; they work with any font.
- **Read.** Open any Wikipedia article. *Scroll to animate* makes scrolling time: lines gather at the bottom of the screen, hold while you read, and scatter at the top. *Whole page at once* puts every line on one clock with Play and a scrubber. The masses stay in view while you read unless you check *Hide masses while reading*. *One gravity for the whole page* makes every body in the article pull on every other before and after the writing. Links work.
- **Add a font.** Drop in a font file and watch every letter being solved. a to z takes 10 seconds to 2 minutes on a 10-core M5 depending on the font, longer with *Slow motion* on. The result is remembered in that browser. *Download spec* saves the chosen font as the file described below.

Pens and masses start out as the same kind of speck, so nothing gives the words away. Each is a star of its own: most are faint and a few are bright, and most are white, some a little yellow or orange, some a little blue. Masses keep most of that next to a letter. In a word you type, each body has a dot at its head as well, as wide as a ball of its mass would be. It is white in the middle, and its light falls off around that as a star's does in a photo. Pens weigh nothing, and look like the lightest masses. Pens take on ink, weight and color only as the reading moment nears, then turn back into specks (`viewer/guise.js`).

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

That is the app. On the home page a letter stays private after it is written, and never comes back.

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

The six added fonts and the emoji were solved with the browser solver, except for ⇓, which came from the command line.

## Next

What has been tried so far, and why it did or did not work, is in [HISTORY.md](HISTORY.md).

- **Ink width from speed.** A slow pen pools, a fast one thins. Choosing pen speed from `thickness` would let thick-thin fonts come out of the motion itself.
- **Closer to the font.** Letters typically sit within 0.05% of x-height of their centre line, but corners are rounded and strokes stop at centre lines.
- **One gravity all the time, writing included.** Works for whole words (`tools/word.mjs`, shown on the Discovery page) but is not in the app yet. Solving a word's letters all together gets slow quickly: 6, 42, 58, 175, 287 and 723 seconds of processor time for 1 to 6 letters (the middle of three runs, except one run of 6), and 7 letters had not finished after 945. Much faster: start from the letters already solved, set them 12 x-heights apart in depth, which the front view cannot see, and re-solve each against the others' moving pull, a few rounds. That joins a 35-letter sentence in 14 seconds. Neighbours need at least 4 x-heights of depth between them; at 0 or 1 it fails.

## Tests

`make test` checks that the stepping reverses, that fonts split into sensible strokes, that the site's own engine draws every saved letter on its line (including when flown forward from the rewound past), that the browser solver turns a plain shape into a letter drawn by gravity alone, that a saved font can be redrawn from its file alone, that solved letters can be joined in one gravity, that in the recordings of the whole page every letter lands on its shape and then leaves by its own gravity alone, that time only moves forward as you scroll down, and that the whole-page gravity agrees with adding up every pair.

DejaVu Sans ships under its own licence (`viewer/fonts/LICENSE_DEJAVU`), and so do the emoji. The other six are under the SIL Open Font License 1.1 (`viewer/fonts/LICENSE_*`), as are the asterized versions of them here. Article text is fetched live from Wikipedia (CC BY-SA 4.0) and is not stored here.
