import os
from pathlib import Path
import subprocess

def run_mode1():
    os.system('start Unity_exe/mode1/mode1.exe')
    # os.system('start Unity_exe/modegxx/mode2.exe')

    return 

def run_mode2():
    os.system('start Unity_exe/mode2/mode2.exe')
    # os.system('start Unity_exe/modegxx2/mode2.exe')
    # os.system('start Unity_exe/mode3/mode2.exe')

    return
def run_mode3(headless=False, log_file=None):
    executable = Path(__file__).resolve().parents[1] / 'Unity_exe/global_exe/global1.exe'
    if not executable.is_file():
        raise FileNotFoundError(f'Unity viewer not found: {executable}')
    command = [str(executable)]
    if headless:
        command.extend(['-batchmode', '-nographics'])
    if log_file:
        command.extend(['-logFile', str(log_file)])
    return subprocess.Popen(command, cwd=executable.parent)

def run_mode_compare_global():
    os.system('start Unity_exe/global_exe/global1.exe')
    return
def run_mode4():
    # os.system('start Unity_exe/mode1/mode1.exe')
    os.system('start Unity_exe/mode_local/mode2.exe')
    # os.system('start Unity_exe/modegxx/mode2.exe')
    return 
def run_mode_up():
    os.system('start Unity_exe/vis1_upper/vis_up_7.exe')
    return

def run_mode_micai():
    os.system('start Unity_exe/1/visual.exe')
    return

def run_mode_girl():
    os.system('start Unity_exe/girl/visual.exe')
    return

def run_mode_vision():
    os.system(r'F:\VisionPose\unity\visual.exe')
    return
