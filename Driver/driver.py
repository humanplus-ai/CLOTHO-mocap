import os

def run_mode1():
    os.system('start Unity_exe/mode1/mode1.exe')
    # os.system('start Unity_exe/modegxx/mode2.exe')

    return 

def run_mode2():
    os.system('start Unity_exe/mode2/mode2.exe')
    # os.system('start Unity_exe/modegxx2/mode2.exe')
    # os.system('start Unity_exe/mode3/mode2.exe')

    return
def run_mode_single_global():
    from pathlib import Path
    import subprocess
    player = Path(__file__).resolve().parents[1] / 'Unity_exe' / 'single_studio_exe' / 'FGPSingle.exe'
    if not player.is_file():
        raise FileNotFoundError(f"Single Unity player not found: {player}. Run tools/unity_style/build_studio.py first.")
    return subprocess.Popen([str(player)], cwd=str(player.parent))


def run_mode_single_global_michelle():
    from pathlib import Path
    import subprocess
    player = Path(__file__).resolve().parents[1] / 'Unity_exe' / 'michelle_exe' / 'FGPMichelle.exe'
    if not player.is_file():
        raise FileNotFoundError(f"Michelle Unity player not found: {player}. See tools/unity_michelle/README.md")
    return subprocess.Popen([str(player)], cwd=str(player.parent))


def run_mode_single_global_ybot():
    from pathlib import Path
    import subprocess
    player = Path(__file__).resolve().parents[1] / 'Unity_exe' / 'ybot_exe' / 'FGPYBot.exe'
    if not player.is_file():
        raise FileNotFoundError(f"YBot Unity player not found: {player}. See tools/unity_ybot/README.md")
    return subprocess.Popen([str(player)], cwd=str(player.parent))


def run_mode3():
    return run_mode_single_global()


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
