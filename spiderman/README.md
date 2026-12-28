# Spider-Man between your hands

Frame a window with your thumbs and index fingers: it shows a colour lens. Pinch both hands shut, open them again, and the window
shows Spider-Man in front of a New York skyline, moving with your head. Free, made on the Mac, no AI video tool.

![Holding a window between two hands: a colour lens, then a pinch, then Spider-Man in New York](../img/spiderman.gif)

**The trick:** Spider-Man is one still picture. He is cut out, laid over an empty city, and moved to follow your head in the clip.
You only see him through the window, so one good picture is enough.

## What you need

macOS for filming (the rest should run anywhere, but I've only used it on a Mac), Python 3.13 and [ffmpeg](https://ffmpeg.org/).
Install from the main folder with `pip install -r requirements.txt`, and run every command from there too. The hand model (8 MB)
downloads itself on first use.

These go in `spiderman/data/`. **They aren't in this repo**, so bring your own footage and picture:

| File | What it is |
|---|---|
| `take.mp4` | the clean clip of you, filmed with `python -m spiderman film` |
| `picture.png` | the AI picture of the character in front of the new background |
| `character.png` | the character cut out, transparent background, without arms |
| `background.png` | the background with nobody in it |

With all of them there and the settings filled in:

```bash
python -m spiderman video        # about 40 seconds on my Mac; saves spiderman/out/video.mp4
```

## Use your own take

1. **Film:** `python -m spiderman film`. The lens shows live on the Mac, but the saved clip is clean. Takes go to Downloads.
   - Hands closer to the camera than your face, thumb and finger stretched wide: that makes the window tall.
   - Keep your fingertips in shot and mostly face the camera: the mask can move, tilt and grow, but not turn sideways.
   - Have a moment with nothing over your face. Keep the camera still.
2. **Copy it** to `spiderman/data/`, make a copy of `settings.json`, and put the clip's name in your copy.
3. **Look:** `python -m spiderman look --settings my.json` saves a sheet of the take with times on it, and prints when you pinched.
4. **Fill in the settings** (below).
5. **Check stills:** `python -m spiderman stills 2 5.2 8 --settings my.json`. Adjust until the mask covers your face.
6. **Render:** `python -m spiderman video --settings my.json -o ~/Downloads/my_video.mp4`

| Setting | Meaning |
|---|---|
| `start`, `end` | seconds of the take to keep |
| `reveal_pinch` | which pinch brings him in. Bringing your hands together at the very start counts as one, so it is 2 here |
| `clear_face_at` | a second when nothing covers your face. The next two are measured in that frame |
| `your_face` | your face there: centre x, y, half its width, half its height, in the take's pixels |
| `your_head` | where the middle of his head should land, in the take's pixels |
| `their_head` | the middle of his head, in pixels of `character.png` |
| `their_neck` | two heights in `character.png`: chin, and top of the shoulders. Between them, head movement fades into body movement |
| `size` | your head's height in the take ÷ his head's height in `character.png`, a touch bigger so no hair or ears show |
| `outline` | the thin white line round the window |

The numbers in `settings.json` are the ones from my video. Same character, new take: only the first five rows and `size` change.

## Make a character

1. **Get a still from your clip** with your hands up, and give it to an AI picture tool (this one was Gemini):
   > Turn this person into Spider-Man in a realistic red and blue movie suit and full mask, with gloves. Keep the exact same pose, hand
   > and finger positions, framing, room, lighting and 16:9 shape. Photorealistic.
2. **Then change the background** in the same chat. A different world works much better than your own room in a costume:
   > Keep Spider-Man exactly the same: same pose, hands, fingers, size and position. Replace only the background with a realistic New
   > York skyline seen from a high rooftop at golden hour, slightly out of focus, with warm sunlight coming from the right. Remove the
   > bedroom completely. Photorealistic, 16:9.
3. **Make the two pictures.** `character.png`: the character with a transparent background and no arms or hands. `background.png`:
   the same scene with nobody in it, slightly blurred. The easy way is any background remover, then asking the AI tool for the
   empty scene. `python -m spiderman cutout` did both here, but its outlines are drawn by hand for this one picture.
4. Update `their_head`, `their_neck` and `size`.

## How it works

| File | Job |
|---|---|
| `window.py` | finds the fingertips, smooths them looking both ways in time, counts pinches |
| `head.py` | follows points on your face to get each frame's move, tilt and zoom |
| `looks.py` | the colour lens, and the character: head follows yours, shoulders follow less and breathe, city barely moves |
| `edit.py` | puts it in the window and writes the video |
| `film.py` | the recorder: lens live on screen, clean clip saved |
| `cutout.py` | cuts up the picture (this picture only) |

## Learned the hard way

- **Add the character after filming, not live.** Live, a stuck picture with your real face beside it gives it away, and the preview slows down.
- **Leave his hands out.** Only the fingertips fall inside the window, where they look like floating red blobs.
- **The empty background needs care.** Leftover outlines of the old body or hand show up as soon as the window passes over them.
- **Follow the head from one clear frame** whenever possible. Going frame to frame lets small errors add up.
- **Match his head to yours at the window's edge.** That is where a wrong size or position shows.
- **Close the window into a line between the fingertips,** so it never shrinks away from your hands.
- **AI video tools weren't needed.** The free allowances were too small for a clip this long.
