⚠️WORK IN PROGRESS⚠️

# 🧝 Zelda Ocarina Melody Recognizer 🎤🎶
## Intro
The new remake of *The Legend of Zelda: Ocarina of Time* on Nintendo Switch 2 added a feature allowing the player to sing in real life in order to play the ocarina in-game. According to the trailer, you can hum, sing, or whistle. Given that I have neither a Switch 2 nor a high-end PC, I am building a cheap, old-fashioned melody recognizer that uses a standard PC microphone and no deep learning to recognize the 12 melodies from the game. The algorithm is tailored to work with whistling and real instruments, since pitch estimation for humming is quite difficult without modern machine learning.\
The idea is simple: you launch *Zelda: OoT* on your favorite emulator and simultaneously run the main Python script, which constantly listens through your microphone. Whenever the loop recognizes a song, a sequence of synthetic inputs is executed and picked up by the emulator this way, you can ✨control the game with your voice✨.

I want to clarify that AI helped me, though only through online chatbots for hints or small code snippets. No agents or coding assistants like Codex or Claude Code were used; every single step and decision came from my own head. I coded this for the pleasure of solving a problem with a bit of help from a chatbot, not to watch an agent produce AI slop just to fill my GitHub with another repository.

# Tutorial
## Run the python files
Use Python to run `main.py`. Depending on the emulator and controller you use, edit the constant values at the top of the file:\
`XBOX` must be `True` if you use an Xbox controller, or `False` if you use a keyboard.\
`CONSOLE` must be `'N64'` if you use Project64, or `'3DS'` if you use Citra.

## Ocarina Tabs
I couldn't find a single image containing all 12 ocarina melodies from *Zelda: Ocarina of Time* I found a few vibe-coded websites with some well-organized melodies, but never all 12 in one place.
So I decided to make my own cheat sheet. You can find it at `OcarinaTabs/The Legend of Zelda Ocarina of Time - Ocarina Melodies.jpg`. I used the Ocarina-tabs editor [[1]] and Paint.NET to create the visual, using the tabs found at [[2]].\
Here is the ocarina cheat sheet:

<p align="center">
  <img src="./Tuto/The Legend of Zelda Ocarina of Time - Ocarina Melodies.jpg" alt="Tabs for the 12 ocarina melodies from Zelda Ocarina of Time" width="600">
  <br>
  <em>Figure: Tabs for the 12 ocarina melodies from Zelda Ocarina of Time.</em>
</p>

## Python requirements
I developed this project using **Python 3.12.5**.
TODO: add a `requirements.txt`?
Required packages: `pygame`, `scipy`, `numpy`, `sounddevice`, `pyautogui`, `keyboard`

## Input configuration

Simulating inputs is a little tricky, especially when using a controller. This project uses [PyAutoGUI](https://pyautogui.readthedocs.io/) to simulate keyboard presses. This approach is simple, cross-platform, and works directly with most emulators.

There are two possible configurations:

### Using a keyboard

If you play using a keyboard, no additional script is required.

The project maps N64 buttons to keyboard keys through `keyConfiguration.json`. You simply need to configure your emulator so that each N64 button is bound to the corresponding keyboard key.

The default mapping is:

| N64 button | 3DS button | Default keyboard key |
| :--------: | :--------: | :------------------: |
|      A     |      L     |          `a`         |
|    C-Up    |      A     |          `x`         |
|   C-Right  |      Y     |          `b`         |
|   C-Down   |      R     |          `e`         |
|   C-Left   |      X     |          `v`         |

*Default mapping between N64 buttons, 3DS buttons, and keyboard keys.*

You can customize these keys by editing `keyConfiguration.json`. If you do so, remember to update your emulator's input configuration accordingly.

The JSON file defines the mapping between N64 buttons and keyboard keys. If you are using a 3DS emulator such as Citra, refer to the table above to identify the corresponding 3DS buttons.

### Using an Xbox controller

If you prefer using an Xbox controller, `main.py` will run an additional script in parallel:

```bash
xboxToCitraSynthInput.py
```
or
```bash
xboxToProject64SynthInput.py
```

This script runs in the background and listens for five specific Xbox controller inputs:

#### In Citra

- `A` mapped to `A` (3DS)
- `X` mapped to `Y` (3DS)
- `Y` mapped to `X` (3DS)
- `LT` (Left Trigger) mapped to `L` (3DS)
- `RT` (Right Trigger) mapped to `R` (3DS)

Whenever one of these buttons is pressed, the script translates it into the corresponding keyboard key and sends that key to Citra using PyAutoGUI.

These synthetic inputs need to be configured in Citra. My default setup is illustrated below:

<p align="center">
  <img src="./Tuto/CitraInputConfigurationLabelled.png" alt="Citra Xbox controller input configuration" width="600">
  <br>
  <em>Figure 1: Xbox controller configuration in Citra.</em>
</p>

#### In Project64

TODO

#### Remarks

There is no need to emulate the entire controller. The script only handles the five buttons used to play the Ocarina. The analog sticks, D-pad, and other controls can still be handled directly by Citra.

This is actually preferable: analog sticks provide continuous analog input, whereas Ocarina notes are discrete button presses. There is no benefit in routing analog controls through a keyboard-emulation layer.

**Customizing the Xbox mapping**

If you want to change which Xbox buttons trigger Ocarina notes, edit `xboxToCitraSynthInput.py` or `xboxToProject64SynthInput.py`.

If you also want to change the intermediary keyboard keys, you must update:

`keyConfiguration.json`

Make sure the emulator is configured to bind those keyboard keys to the right buttons.

**Important:** Keep the emulator window focused while using PyAutoGUI, since simulated keyboard events are sent to the active window. Also make sure the five physical controller buttons handled by the script are not independently bound to conflicting Ocarina inputs in the emulator. Finally, make sure your controller is connected *before* you run the Python script, because Pygame only initializes the joystick once, at startup.

## Research and development
### Algorithm sketching
#### Note sequence estimation
In this section, I will briefly explain how the algorithm works and which `.py` files to read if you want to dig deeper into how I developed and reached the final version.\
First, I recorded myself whistling all 12 melodies, stored in `Data/AllSongWhistled/m4a/*`. (All the audio I produced is actually in `.wav` format because FFmpeg and Python refuse to get along on my laptop, maybe the problem is the guy between the keyboard and the screen 🤔.)\
The first step consists of cleaning the audio signal by setting every silent section of the recording to a true zero. This guarantees that no phantom notes are extrapolated during silences. To achieve this, we find the signal's peak amplitude and zero out any sample below a small percentage of that peak. Of course, we compute an envelope of the waveform before applying this threshold, because even a high-amplitude sine wave crosses zero twice every period.\
Next, the goal is to transform the time-domain signal into the frequency domain and identify the dominant frequency at each moment. In practice, frequency cannot be estimated at an exact instant due to the Heisenberg uncertainty principle (the time–frequency trade-off), so we estimate it over short time windows instead.\
Specifically, we slice the signal into small chunks and compute an FFT on each, which is exactly what a Short-Time Fourier Transform (STFT) does. For each time chunk, we simply take the `argmax` of its Fourier Transform and treat that frequency as the pitch for the entire chunk. As long as the chunks are short enough, assuming a constant pitch within each chunk is a reasonable approximation. Doing this across all chunks gives us a time series of pitches.\
After this rough pitch extraction, we clean the series: first we convert frequencies to MIDI note numbers, then we apply a median filter to remove spikes and misclassifications. Converting to MIDI ensures that the distance between two notes is always the same regardless of which octave they are played in.\
At this point, we essentially have a piecewise-constant signal and want to find the indices of the breakpoints between plateaus. For this, we use the Python library `ruptures` [[3]]. It detects frequency shifts cleanly, so we just take the average estimated pitch between each pair of consecutive breakpoints and that is how we turn raw audio into a sequence of notes.
If there is a silence between two breakpoints, its averaged value will be `0`. A silence is only kept in the note sequence if its duration exceeds a given threshold (currently 1 second). We do this so that brief pauses in the player's melody don't inject unwanted zeros that would throw off the pointwise loss calculation.

#### Melody comparison
Our goal is to determine whether the audio contains a known melody, fortunately it is much easier to match a melody in a sequence of notes than in raw audio.\
First, we need a reference list of the 12 songs. Zelda Dungeon [[4]] lists each melody as a sequence of N64 controller buttons, and the figure below from Zelda Wiki [[5]] shows how those N64 buttons map to musical pitches:

<p align="center">
  <img src="https://static.wikia.nocookie.net/zelda_gamepedia_en/images/c/c5/Ootpitches.png" alt="Conversion from N64 buttons to musical pitches" width="600">
  <br>
  <em>Figure 2: Conversion from N64 buttons to musical pitches.</em>
</p>

In the notebook `ocarinaMelodies.ipynb`, I stored each melody name paired with its N64 button sequence in a dictionary, then converted those sequences into several formats: English note notation, Fixed Do notation, Hz, and MIDI. All converted melodies were stored in their own dictionaries.\
Finally, I exported those dictionaries into `songDictionaries.py`, so whenever I need the melodies in any format, I don't have to recompute them, I can simply run `from songDictionaries import {dictionary_name}`.\
I also created one extra dictionary containing the first-order differences (derivatives) of the MIDI melodies.\
Instead of matching exact MIDI notes, we compare sequences of pitch intervals (differences between consecutive MIDI notes), which makes recognition invariant to the absolute pitch (key) the player whistles in.\
To detect a melody inside a note sequence, we slide a window over the sequence and compute the norm of `(subsequence - melody)`. I experimented with several losses/norms, including MAE, RMSE, max error, and Huber loss.\
For each melody's pitch-interval sequence, we keep the window with the lowest loss. Before comparing that score against a threshold, we scale it by a song-specific coefficient, because some melodies are naturally easier to whistle/sing and consistently yield lower errors.\
Finally, once the errors are scaled, we pick the lowest score among all 12 melodies and compare it to a common threshold to decide whether a valid melody was played.

### Algorithm tuning and integration tests
To make tuning easy, I defined all parameters as uppercase constants at the top of each Python file.

For integration testing, I wrote `test_MelodyDetectionAlgorithm.py` (prefixed with `test_` so `pytest` discovers it automatically). It runs the detection and identification pipeline on 12 pre-recorded `.wav` files, one for every melody in the game and asserts that each song is correctly identified.

### Development of `main.py`
`main.py` is a lightweight launcher that runs the other Python scripts in parallel.
In all configurations, it runs `mainListening.py`, which continuously listens to the computer's microphone; if a melody is recognized and the player confirms it by pressing Space, a sequence of synthetic keyboard inputs is sent to the emulator.
If you use a controller, `main.py` also launches `xboxToCitraSynthInput.py` or `xboxToProject64SynthInput.py`, which reads the five Xbox buttons used for the ocarina and instantly translates them into the keyboard inputs expected by the emulator.\
`mainListening.py` doesn't handle the signal-processing math itself, it manages audio capture and orchestration.\
Rather than processing a continuous audio stream directly, I built a loop that records chunks of duration `T` (currently 2 seconds) using [Sounddevice](https://pypi.org/project/sounddevice/) and pushes each amplitude array into a fixed-size queue of length `n` (currently 6).\
This gives us a rolling buffer of `n * T` seconds on which we run the note sequence estimation and melody comparison algorithms described above.\
If a song is recognized, the script waits for a set window (currently 5 seconds) for the player to confirm it by pressing a key (currently Space). Once confirmed, it uses [PyAutoGUI](https://pyautogui.readthedocs.io/) to play the song in-game and clears the queue so the same performance isn't recognized twice.

### Summary
Overall, the workflow is straightforward: `main.py` launches `mainListening.py` along with the Xbox controller input bridge (`xboxTo***SynthInput.py`) when needed.
`mainListening.py` records audio and keeps the last `n * T` seconds in a rolling queue. It calls `utils/toneSequenceEstimation` to turn the audio signal into a list of MIDI notes. That list is differentiated and compared via a sliding window against the differentiated MIDI sequences of the 12 Zelda melodies stored in `utils/songDictionaries`. If a window scores below the error threshold (and the player confirms), `utils/keyboardInterraction` simulates the sequence of keyboard inputs read by the emulator to play the song.

# Credits
## Bibliography
- [[1]] Ocarina-tabs editor: https://panzi.github.io/ocarina_tabs/
- [[2]] Game melodies ocarina tabs: https://traxitabs.tumblr.com/search/requiem
- [[3]] `ruptures` Python library: https://github.com/deepcharles/ruptures *(btw, I had the opportunity to attend Charles Truong's tutorials during my studies, I highly recommend checking out his work)*
- [[4]] Ocarina melodies in-game button sequences: https://www.zeldadungeon.net/wiki/Ocarina_of_Time_Songs
- [[5]] Conversion from in-game buttons to pitches: https://zelda.fandom.com/wiki/Ocarina_of_Time_(Item)
- [[6]] Ocarina C5-tone sample: https://freewavesamples.com/kawai-k5000w-ocarina-c5
- [[7]] Zelda sound effects: https://noproblo.dayjo.org/zeldasounds/

[1]: https://panzi.github.io/ocarina_tabs/
[2]: https://traxitabs.tumblr.com/search/requiem
[3]: https://github.com/deepcharles/ruptures
[4]: https://www.zeldadungeon.net/wiki/Ocarina_of_Time_Songs
[5]: https://zelda.fandom.com/wiki/Ocarina_of_Time_(Item)
[6]: https://freewavesamples.com/kawai-k5000w-ocarina-c5
[7]: https://noproblo.dayjo.org/zeldasounds/

## My personal contributions
- `readme.md`
- `*.py`
- `*.ipynb`
- `/utils/*.py`
- `Data/ZeldaLullabyForPoc/*`
- `Data/AllSongsWhistled/*`
- `Tuto/*` *(The work is mine, though I used a GitHub tool to generate the tabs; see `OcarinaTabs/Infos.txt` for details)*