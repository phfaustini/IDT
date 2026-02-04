import os
import argparse

def get_parser():
    parser = argparse.ArgumentParser()

    # ---training params---
    parser.add_argument("--log_path", type=str, default="./log")
    parser.add_argument("--dataset", type=str, default="shakespeare")
    parser.add_argument("--save_path", type=str, default="./trained_model") 
    parser.add_argument("--model_type", type=str, default="distilroberta-base")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num_labels", type=float, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_len",type=int,default=512)
    parser.add_argument("--batch_size",type=int,default=8)
    parser.add_argument("--use_cuda", type=bool, default=True)
    parser.add_argument("--num_workers",type=int,default=os.cpu_count())
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--log_steps",type=int,default=50) 
    parser.add_argument("--eval_steps",type=int,default=50)
    parser.add_argument("--project_folder", type=str, default="/home/pedro/Projects/PrivacyAttack/privacy_attack")

    # ---CusText params---
    parser.add_argument("--eps", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--embedding_type", type=str, default="glove.6B.50d")
    parser.add_argument("--mapping_strategy", type=str, default="conservative")
    parser.add_argument("--privatization_strategy", type=str, default="s1")
    parser.add_argument("--save_stop_words", type=bool, default=False)
    return parser
