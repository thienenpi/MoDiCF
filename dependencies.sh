# conda may be installed but not on PATH (non-interactive shell skips ~/.bashrc)
if ! command -v conda >/dev/null 2>&1; then
    for d in "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda /opt/miniconda3; do
        [ -x "$d/bin/conda" ] && { export PATH="$d/bin:$PATH"; break; }
    done
fi
# fresh machine (e.g. vast.ai) without conda: install Miniconda to ~/miniconda3
if ! command -v conda >/dev/null 2>&1; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$HOME/miniconda3" && rm /tmp/miniconda.sh
    # put the hook at the TOP of ~/.bashrc: the .slurm jobs `source ~/.bashrc` from a
    # non-interactive shell, and Ubuntu's .bashrc returns early for those
    touch ~/.bashrc
    { echo "source $HOME/miniconda3/etc/profile.d/conda.sh"; cat ~/.bashrc; } > /tmp/brc && mv /tmp/brc ~/.bashrc
    export PATH="$HOME/miniconda3/bin:$PATH"
fi

# make `conda activate` work when run as `bash dependencies.sh`
source "$(conda info --base)/etc/profile.d/conda.sh"
# create env once (skipped if it already exists); auto-accept the Anaconda channel ToS
conda env list | grep -q '^thesis ' || CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes conda create -y -n thesis python=3.10
conda activate thesis
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt