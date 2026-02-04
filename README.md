#### Set Up:
    1  sudo apt update
    2  sudo apt upgrade
    3  sudo apt install nvidia-driver-535
    4  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    5  sh Miniconda3-latest-Linux-x86_64.sh 
    6  source .bashrc
    7  conda create -n py python==3.11
    8  pip install -r requirements.txt --no-cache-dir
