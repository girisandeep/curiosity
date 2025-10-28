# These are strong defaults that typically produce motion/exploration:
python icm_ppo.py \
  --env ALE/MontezumaRevenge-v5 --cnn --frame-stack 4 \
  --num-envs 4 --n-steps 256 \
  --feat-dim 512 --beta 0.2 \
  --eta 0.1 --int-coef 1.0 --ext-coef 0.0 \
  --entropy-coef 0.005 --clip-coef 0.1 \
  --save-interval 8192
  --total-steps 5000000
  
# Old
# python icm_ppo.py --env ALE/MontezumaRevenge-v5 --cnn --frame-stack 4 --total-steps 5000000 --save-interval 8192
