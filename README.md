# CERD

Run the commands from the directory containing `run.py` on Linux with Conda, Git, an NVIDIA GPU, and the CUDA 11.8 toolkit.

## 1. Install

```bash
conda create -n cerd python=3.10 -y
conda activate cerd
python -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==1.26.4 packaging ninja wheel einops
python -m pip install --no-build-isolation -r requirements.txt
```

## 2. Prepare data and pretrained models

Download [Houston2013, Berlin, and Augsburg from OSF](https://osf.io/uezq8/overview?view_only=355da5c8ba8a454d8b794fd81f079908). Extract the `.mat` files directly into `data/Houston2013/`, `data/Berlin/`, and `data/Augsburg/`, respectively.

```bash
git clone https://github.com/WHU-Sigma/HyperSIGMA.git pretrained/HyperSIGMA/HyperSIGMA-main
git -C pretrained/HyperSIGMA/HyperSIGMA-main checkout 07e9ea24e3072fcb5c3a92a2bcb8185e43b295b9
```

Save the [spectral checkpoint](https://huggingface.co/WHU-Sigma/HyperSIGMA/resolve/main/spec-vit-base-ultra-checkpoint-1599.pth?download=true) and [spatial checkpoint](https://huggingface.co/WHU-Sigma/HyperSIGMA/resolve/main/spat-vit-base-ultra-checkpoint-1599.pth?download=true) in `pretrained/HyperSIGMA/` with their original filenames.

## 3. Train and evaluate

```bash
conda activate cerd
python run.py --dataset Houston2013 --gpu_id 0
```

