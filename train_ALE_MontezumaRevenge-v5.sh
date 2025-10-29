# python icm_ppo.py --env ALE/MontezumaRevenge-v5 --cnn --frame-stack 4 --num-envs 4 --save-interval 8192 --total-steps 5000000

python icm_ppo.py \
  --env ALE/MontezumaRevenge-v5 --cnn --frame-stack 4 \
  --num-envs 4 --n-steps 256 \
  --feat-dim 512 --beta 0.2 \
  --eta 0.05 --int-coef 1.0 --ext-coef 0.0 \
  --entropy-coef 0.02 \
  --clip-coef 0.1 \
  --ppo-lr 2.5e-4 --icm-lr 5e-4 \
  --save-interval 81920 \
  --total-steps 5000000 \

# Std Rewards
# python icm_ppo.py \
  # --env ALE/MontezumaRevenge-v5 --cnn --frame-stack 4 \
  # --num-envs 4 --n-steps 256 \
  # --feat-dim 512 --beta 0.2 \
  # --eta 0.1 --int-coef 1.0 --ext-coef 0.0 \
  # --entropy-coef 0.02 --clip-coef 0.1 \
  # --save-interval 8192 \
  # --total-steps 5000000
  
# Old
# python icm_ppo.py --env ALE/MontezumaRevenge-v5 --cnn --frame-stack 4 --total-steps 5000000 --save-interval 8192
