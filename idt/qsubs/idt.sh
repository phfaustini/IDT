python -u /mnt/sdd/PrivacyAttack/privacy_attack/run_idt.py \
--batch_size 16 --dataset pastel_politics_education --debug 0 --device cuda \
--do_attackers 1 --do_victims 1 --epochs 15 \
--experiment_name 0 --flip_privacy_utility 0 \
--lr 3e-5 --model_name distilroberta-base --glove_dim 200 \
--project_folder /mnt/sdd/PrivacyAttack/privacy_attack \
--shadows 1 --shadow_type distilroberta-base --allow_verb_noun_swap 0 \
--ablation 0 --n_words_priv 0 --n_words_util 0

python -u /mnt/sdd/PrivacyAttack/privacy_attack/run_idt.py \
--batch_size 8 --dataset shakespeare --debug 0 --device cuda \
--do_attackers 1 --do_victims 1 --epochs 30 \
--experiment_name 0 --flip_privacy_utility 0 \
--lr 3e-5 --model_name distilroberta-base --glove_dim 200 \
--project_folder /mnt/sdd/PrivacyAttack/privacy_attack \
--shadows 1 --shadow_type distilroberta-base --allow_verb_noun_swap 0 \
--ablation 0 --n_words_priv 0 --n_words_util 0

python -u /mnt/sdd/PrivacyAttack/privacy_attack/run_idt.py \
--batch_size 16 --dataset toefl --debug 0 --device cuda \
--do_attackers 1 --do_victims 1 --epochs 10 \
--experiment_name 0 --flip_privacy_utility 0 \
--lr 3e-5 --model_name distilroberta-base --glove_dim 200 \
--project_folder /mnt/sdd/PrivacyAttack/privacy_attack \
--shadows 1 --shadow_type distilroberta-base --allow_verb_noun_swap 0 \
--ablation 0 --n_words_priv 0 --n_words_util 0

python -u /mnt/sdd/PrivacyAttack/privacy_attack/run_idt.py \
--batch_size 64 --dataset trustpilot --debug 0 --device cuda \
--do_attackers 1 --do_victims 1 --epochs 10 \
--experiment_name 0 --flip_privacy_utility 0 \
--lr 3e-5 --model_name distilroberta-base --glove_dim 200 \
--project_folder /mnt/sdd/PrivacyAttack/privacy_attack \
--shadows 1 --shadow_type distilroberta-base --allow_verb_noun_swap 0 \
--ablation 0 --n_words_priv 0 --n_words_util 0

python -u /mnt/sdd/PrivacyAttack/privacy_attack/run_idt.py \
--batch_size 64 --dataset trustpilot_location --debug 0 --device cuda \
--do_attackers 1 --do_victims 1 --epochs 10 \
--experiment_name 0 --flip_privacy_utility 0 \
--lr 3e-5 --model_name distilroberta-base --glove_dim 200 \
--project_folder /mnt/sdd/PrivacyAttack/privacy_attack \
--shadows 1 --shadow_type distilroberta-base --allow_verb_noun_swap 0 \
--ablation 0 --n_words_priv 0 --n_words_util 0

python -u /mnt/sdd/PrivacyAttack/privacy_attack/run_idt.py \
--batch_size 64 --dataset trustpilot_age --debug 0 --device cuda \
--do_attackers 1 --do_victims 1 --epochs 10 \
--experiment_name 0 --flip_privacy_utility 0 \
--lr 3e-5 --model_name distilroberta-base --glove_dim 200 \
--project_folder /mnt/sdd/PrivacyAttack/privacy_attack \
--shadows 1 --shadow_type distilroberta-base --allow_verb_noun_swap 0 \
--ablation 0 --n_words_priv 0 --n_words_util 0
