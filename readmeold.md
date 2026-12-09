⚠️WORK IN PROGRESS⚠️

# 🧝 Zelda Ocarina Melody Recognizer 🎤🎶​
## Intro
The new remake of Legend of Zelda Ocarina of Time on Nintendo Switch 2 added a feature allowing the player to sing in real life in order to play ocarina in game. You can hum, sing or whistle according to the trailer. Given that I have no Switch 2 nor good PC, I am building a cheap and old fashioned melody recognizer that uses the PC microphone and no deep learning to recognize one of the 12 melodies from the game. The algorithm is tailored to work with whistle and real instruments because tone estimation is quite hard for huming, especially without modern machine learning.\
The idea is that you launch Zelda OOT on your favourite emulator and simultaneously you run the main python script that listens through the microphone constantly, if the loop recognize a song, then a sequence of synthetic input is executed and therefore detected by the emulator, this way you can ✨control the game, with your voice✨.

I want to precise that AI help me, but only online chatbot for hints or for small parts of function. No agent or code assistant like codex or Claude code have been used, every single step and decision come from my mind. I coded for the pleasure of solving a problem, with the help of chatbot but I didn't watched an agent produce AI slop to fill my GitHub with another Repository.

# Tutorial
## Run the python files
Use python to run main.py. Depending on the emulator and the controller you use, edit the constants values at the beginning.\
`XBOX` must be `True` if you use an xbox controller, `False` if you use a keyboard.\
`CONSOLE` must be `N64` if you use Project64, `3DS` if you use Citra.

## Ocarina Tabs
I have not found an image with all the 12 ocarina melodies from Zelda Ocarina of Time, I have found some vibe coded website with some melodies well organized but never all 12 at the same place.
So I decided to create my own sheet, you can find it at this path `OcarinaTabs/The Legend of Zelda Ocarina of Time - Ocarina Melodies.jpg`, I used [4] and paint.net to create the visual, the ocarina tabs are found at [5].\
Here is the ocarina cheat sheet :

<p align="center">
  <img src="./Tuto/The Legend of Zelda Ocarina of Time - Ocarina Melodies.jpg" alt="Description" width="600">
  <br>
  <em>Figure : Tabs for the 12 ocarina melodies from Zelda Ocarina of Time.</em>
</p>

## Python requirements
The python version I use is Python 3.12.5
TODO : maybe a requirement.txt?
pygame, scipy, numpy, sounddevice, pyautogui, keyboard

## Input configuration

Simulating inputs is a little tricky, especially when using a controller. This project uses [PyAutoGUI](https://pyautogui.readthedocs.io/) to simulate keyboard presses. This approach is simple and cross-platform, and works directly with most emulators.

There are two possible configurations:

### Using a keyboard

If you play using a keyboard, no additional script is required.

The project maps N64 buttons to keyboard keys through `keyConfiguration.json`. You simply need to configure your emulator so that each N64 button is associated with the corresponding keyboard key.

The default mapping is:

| N64 button | 3DS button | Default keyboard key |
| :--------: | :--------: | :------------------: |
|      A     |      L     |          `a`         |
|    C-Up    |      A     |          `x`         |
|   C-Right  |      Y     |          `b`         |
|   C-Down   |      R     |          `e`         |
|   C-Left   |      X     |          `v`         |  

*Default mapping between N64 buttons, 3DS buttons and keyboard keys.*

You can customize these keys by editing `keyConfiguration.json`. If you do so, remember to update your emulator's input configuration accordingly.

The JSON file defines the mapping between N64 buttons and keyboard keys. If you are using a 3DS emulator such as Citra, use the table above to identify the corresponding 3DS buttons.

### Using an Xbox controller

If you prefer using an Xbox controller, main will run in parallel the additional script:

```bash
xboxToCitraSynthInput.py 
```
or 
```bash
xboxToProject64SynthInput.py 
```

This script runs in the background and listens for five specific Xbox controller inputs:

#### In Citra

- A mapped to A(3DS)
- X mapped to Y(3DS)
- Y mapped to X(3DS)
- LT (Left Trigger) mapped to L(3DS)
- RT (Right Trigger) mapped to R(3DS)

Whenever one of these buttons is pressed, the script translates it into the corresponding keyboard key and sends that key to Citra using PyAutoGUI.

These synthetic inputs need to be reported in Citra emulator. My default configuration is illustrated below:

<p align="center">   
  <img src="./Tuto/CitraInputConfigurationLabelled.png" alt="Citra Xbox controller input configuration" width="600">   
  <br>   
  <em>Figure: Xbox controller configuration in Citra.</em> 
</p>

#### In Project64

TODO

#### Remarks

There is no need to emulate the entire controller. The script only handles the five buttons used to play the Ocarina. The analog sticks, D-pad and other controls can still be handled directly by Citra.

This is actually preferable: analog sticks provide continuous analog input, whereas Ocarina notes are discrete button presses. There is no benefit in routing analog controls through a keyboard-emulation layer.

**Customizing the Xbox mapping**

If you want to change which Xbox buttons trigger Ocarina notes, edit `xboxToCitraSynthInput.py` or `xboxToProject64SynthInput.py`.

If you also want to change the intermediary keyboard keys, you must also update :

`keyConfiguration.json`

Make sure that the emulator is configured to associate those keyboard keys with the correct buttons.

**Important:** Keep the emulator focused while using PyAutoGUI, since simulated keyboard events are sent to the active window. Also make sure the five physical controller buttons used by the script are not independently bound to conflicting Ocarina inputs in the emulator. Ultimately make sure your controller is connected before you run the python script because the pygame init of the joystick is only done once, at the beginning of the running.


## Research and development
### Algorithm sketching
#### Note sequence estimation
In this section I am going to briefly explain how the algortihm works and tell you which .ipynb notebook you should read and in which order, especially if you want to understand deeply how I came to the final algorithm and how I developed it.\
First of all I recorded myself whistleling the 12 melodies stored at `Data/AllSongWhistled/m4a/*`. (All the audio I produced is in .wav format cause ffmpeg and python do not agree on working together on my laptop, maybe the problem is the guy between the keyboard and the screen 🤔).\
The first step consists of cleaning the audio signal, by setting to a true zero value every silence in the recording. By doing that we ensure that no extrapolated note is recognized during a silence. To achieve that, we look at the highest amplitude and remove every value lower than a small percentage of this highest value. Of course we look an enveloppe of the curve before applying the inequality because even a high amplitude sinus goes trough zero every period.\
Then the goal is to turn the temporal signal into a frequential signal and identify the prevalent frequency at each time, in reality the frequency can not be estimated at each time due to Heisenberg inequality, however we can still estimate it on short periods.\
Basically we a going to take some small chunk of the signal and perform a FFT on it, this is exaclty the behavior of Short Time Fourier Transform. Then for a temporal chunk we are simply going to take the argmax of its Fourier Transform, we will consider this frequency as the pitch for the whole chunk. If chunk are small enough saying that the frequency is constant during the chunk is not a huge approximation. We do this for every single temporal chunk. This gives a time series of pitches.\
After this rough pitch extraction we will clean it a bit, first we convet it to midi and then we apply a median filtering to remove pikes and inacurate classifications. We convert it to midi so the difference between two notes is always the same, no matter which octave they belong to.\
Now we basically have a piecewise constant signal and we want to detect the index of the break points between the different plateaus. To do so we use the python Library called Rupture [1]. This will cleverly detect frequency changes, we just have to take the average of the estimated pitch between each pair of consequent break points and this is how we go from an audio signal to a sequence of notes.
If there is a silence between two breakpoints, it will be represented by a frequency of 0 (by the averaging operation). A silence is only kept if its duration is greater than a certain constant (1 second atm), if so we have a tone of 0 in list of tones. We are doing this, because we want that when the player does a small silence in its melody this doenst parasite the tone sequence by putting a 0 that will ruin the pointwise loss computation.

#### Melody comparison
The original goal was to know if the audio contains a known melody, fortunately it is easier to identify it in a sequence of note rather than in a raw audio signal.\
We need to have a list of the 12 songs, [2] lists those melody as sequences of N64 Controller Button, the following image from [3] shows the conversion from N64 Button to tone :

<p align="center">
  <img src="https://static.wikia.nocookie.net/zelda_gamepedia_en/images/c/c5/Ootpitches.png" alt="Description" width="600">
  <br>
  <em>Figure 1: Conversion N64 Button to tone.</em>
</p>

I stored those melody names paired with the N64 buttons sequences into a dictionary. I have done that in the notebook ocarinaMelodies.ipynb, then I converted this sequences of N64 buttons into different formats : English notation, Fixed Do key notation, Hz and MIDI. All those converted song were also stored into corresponding dictionaries in the notebook.\
Finally I exported all the produced dictionaries as text and paste them into the file songDictionaries.py, this way if I want to get the melodies in any format I don't need to compute it I can simply use `from songDictionaries import {The dictionary I need}`.\
Actually I created one more dictionary the differentiate of MIDI melodies.\
Instead of matching the exact sequence of MIDI notes, we compare the sequence of pitch intervals (MIDI note differences), making the recognition invariant to the absolute pitch of the performance.\
To detect a melody in a sequence of notes we just do a sliding window on the sequence and compute the norm of (subsequence - melody), I tried different losses/norm such as mae, rmse, max and huber.\
Then among all widows we take the one which has the lowest loss and we repeat this for every melody tone diff.\
Before comparing this score with a threshold we scale it by a coefficient that depends on the songwe are currently looking for, because some song are naturally easier to sing, leading to lower errors. \
Finally, given that we scaled the errors we can look for the lowest among all the 12 melodies, then compare it to a common threshold to decide wether there is a melody played or not.

### Algorithm tuning and integration tests
To tune algorithm easily I choosed to set every parameters as constants (in capital letters) at the beginning of each python files.

In terms of integration tests, I wrote one python file : `test_MelodyDetectionAlgorithm.py` that has the prefix 'test' so it can work with pytest. This file basically runs the detection and identification algorithms on 12 .wav files corresponding to every single melody present in the game. The script check every pre-recorded song and ensure the right melody is detected.

### Development of main.py
main.py is simple script which calls other python files in parallel.
In any case this script will call `mainListening.py`, that run a loop in which python listen to the computer microphone, if a melody is sung and if the player confirm the song using space, then a sequence of keyboard input will be played. 
If you use a controller the main will also call `xboxToCitraSynthInput.py` or `xboxToProject64SynthInput.py`, this script will read the Xbox button that are used for ocarina playing and instalntly simulate corresponding keyboard input read by the emulator.\
The mainListening does no computation, but it is the script that listen to the microphone.\
There is no way in python to listen continuously to the microphone in python, so I made a loop, and at each iteration, we listen for a certain duration T (2 secs atm) with the library [Sounddevice](https://pypi.org/project/sounddevice/). And after those two seconds we push this array of amplitude into a fixed queue of size n (length of 6 atm).\
This way we have a record of n*T seconds, on which we can apply the tone sequence estimation and melody comparison algorithm described previously.\
If a song is recognized we wait the player to press a key to validate the song (Space atm) during a certain duration (5 seconds atm) and if the player validate we use [PyAutoGUI](https://pyautogui.readthedocs.io/) to simulate the song and we empty the queue to ensure we do not recognize twice one melody sung by the player.\

### Summary
Finaly the working is pretty simple, we run main which runs mainListening and the xbox controller input bridge (xboxTo***SynthInput) if needed.
The script mainListening records the audio and store the last x seconds in a queue. It calls utils/toneSequenceEstimation to convert a signal into a list of midi tones. This list of midi tones is derivated and compared using a sliding windows to the derivatives of the midi tones of the 12 zelda melodies that are stored in utils/songDictionaries. If there is a window with a low error, we can call utils/keyboardInterraction to simulate a sequence of keyboard input that will be read by the emulator to play a song.

# Credits
## Bibliography
[1] Rupture python library : https://github.com/deepcharles/ruptures, btw I had the opportunity to attend Charles Truong's tutorials during my studies, I highly recommend that you check out his work.

[2] Ocarina melodies in-game button sequences : https://www.zeldadungeon.net/wiki/Ocarina_of_Time_Songs.

[3] Conversion from in game button to tone : https://zelda.fandom.com/wiki/Ocarina_of_Time_(Item).

[4] Ocarina-tabs editor : https://panzi.github.io/ocarina_tabs/.

[5] Game's melodies Ocarina-tabs : https://traxitabs.tumblr.com/search/requiem.

[] Ocarina C5-tone sample : https://freewavesamples.com/kawai-k5000w-ocarina-c5.

[] Zelda sound effects : https://noproblo.dayjo.org/zeldasounds/.






## My personnal contributions :
readme.md

*.py

*.ipynb

/utils/*.py

Data/ZeldaLullabyForPoc/* 

Data/AllSongsWhistled/*

Tuto/* (The work is mine but I used a tool from github to produce it, if you want more informations, look at OcarinaTabs/Infos.txt)