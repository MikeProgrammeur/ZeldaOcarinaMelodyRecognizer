# in this file we are going to run one or two script in parallel.
# if you use a keyboard, only mainListening.py will be launched since it can handle the key simulation
# if we you use a xbox controller, we will run an additional script that will act between the Xbox controller and citra, by listening to the button assigned for ocarina playing and directly simulate them as keyboard input    
import subprocess
import sys

XBOX = True
CONSOLE = '3DS'
DEBUG = True  # Set to False to disable debug mode

if __name__ == "__main__":
    # [1] Build the list of scripts to run (validates CONSOLE before launching anything)
    # Build commands as lists: [script_name, arg1, arg2, ...]
    commands = [["mainListening.py"]]
    if DEBUG:
        commands[0].append("--debug")

    if XBOX:
        match CONSOLE:
            case '3DS':
                commands.append(["xboxToCitraSynthInput.py"])
            case 'N64':
                commands.append(["xboxToProject64SynthInput.py"])
            case _:
                raise ValueError(
                    f"Please give a valid CONSOLE name, current value is '{CONSOLE}' "
                    "while only '3DS' and 'N64' are accepted."
                    )

    processes = []
    # [2] Launch all scripts simultaneously
    try:
        for cmd in commands:
            print(f"Starting {' '.join(cmd)}...")
            p = subprocess.Popen([sys.executable, *cmd])
            processes.append(p)
        # [3] Wait for all scripts to finish
        for p in processes:
            p.wait()
    except KeyboardInterrupt:
        for p in processes:
            p.terminate()
        for p in processes:
            p.wait()
            
 