#nohup sh baseline_advbacktrans.sh &> nohup_advbacktrans.sh.out &
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset shakespeare --translator_path  --project_folder /mnt/sdd/PrivacyAttack/privacy_attack
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset toefl --translator_path /mnt/sdd/PrivacyAttack/BackTrans/models/toefl/3/translator/final_model --project_folder /mnt/sdd/PrivacyAttack/privacy_attack
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset trustpilot --translator_path /mnt/sdd/PrivacyAttack/BackTrans/models/trustpilot/3/translator/final_model --project_folder /mnt/sdd/PrivacyAttack/privacy_attack
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset trustpilot_location --translator_path /mnt/sdd/PrivacyAttack/BackTrans/models/trustpilot_location/3/translator/final_model --project_folder /mnt/sdd/PrivacyAttack/privacy_attack
python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset trustpilot_age --translator_path /mnt/sdd/PrivacyAttack/BackTrans/models/trustpilot_age/3/translator/final_model --project_folder /mnt/sdd/PrivacyAttack/privacy_attack

#python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset shakespeare --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset toefl --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset trustpilot --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
#python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset trustpilot_location --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
python -u /mnt/sdd/PrivacyAttack/privacy_attack/adv_backtrans_baseline.py --dataset trustpilot_age --project_folder /mnt/sdd/PrivacyAttack/privacy_attack --run_sentence_metrics 1
