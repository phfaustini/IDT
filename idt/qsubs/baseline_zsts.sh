#nohup sh baseline_zsts.sh &> nohup_zsts.sh.out &
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset shakespeare --project_folder /mnt/sdd/PrivacyAttack/privacy_attack
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset toefl --project_folder /mnt/sdd/PrivacyAttack/privacy_attack
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset trustpilot --project_folder /mnt/sdd/PrivacyAttack/privacy_attack
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset trustpilot_location --project_folder /mnt/sdd/PrivacyAttack/privacy_attack
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset trustpilot_age --project_folder /mnt/sdd/PrivacyAttack/privacy_attack

python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset shakespeare --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset toefl --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset trustpilot --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset trustpilot_location --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/zsts_attack_baseline.py --dataset trustpilot_age --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1

python -u /mnt/sdd/PrivacyAttack/privacy_attack/presidio_attack_baseline.py --dataset shakespeare --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/presidio_attack_baseline.py --dataset toefl --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/presidio_attack_baseline.py --dataset trustpilot --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/presidio_attack_baseline.py --dataset trustpilot_location --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/presidio_attack_baseline.py --dataset trustpilot_age --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
