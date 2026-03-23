import json
import os
import numpy as np
from tqdm import tqdm
import pandas as pd
from datasets import load_from_disk

#from zhconv import convert

def process_bell_2m(dataset_path):
    """ https://huggingface.co/datasets/BelleGroup/train_2M_CN
    """
    dataset = load_from_disk(dataset_path)
    total_lines = []
    
    for line in tqdm(dataset['train']):
        instruction = line["instruction"]
        input_str = line["input"]
        answer = line["output"]
        
        question = instruction + input_str

        data_dict = {
            "question": question,
            "answer": answer
        }

        processed_line = json.dumps(data_dict, ensure_ascii=False) + '\n' 
        total_lines.append(processed_line)
        
    return total_lines

def process_nlp(dataset_path):
    """ https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M
    """
    dataset = load_from_disk(dataset_path)
    total_lines = []
    
    for line in tqdm(dataset['train']):
        question = line["input"]
        answer = line["target"]

        data_dict = {
            "question": question,
            "answer": answer
        }

        processed_line = json.dumps(data_dict, ensure_ascii=False) + '\n' 
        total_lines.append(processed_line)
        
    return total_lines

def process_tigerbot_sft(dataset_path):
    """ https://huggingface.co/datasets/TigerResearch/sft_zh
    """
    dataset = load_from_disk(dataset_path)
    total_lines = []
    
    for line in tqdm(dataset['train']):
        instruction = line["instruction"]
        input_str = line["input"]
        answer = line["output"]
        
        question = instruction + input_str

        data_dict = {
            "question": question,
            "answer": answer
        }

        processed_line = json.dumps(data_dict, ensure_ascii=False) + '\n' 
        total_lines.append(processed_line)
    
    return total_lines


if __name__=="__main__":

    bell_2m_path = "/home/huihui43/project/tiny-llm-zh/data/sft/train_2M_CN"
    nlp_total_path = "/home/huihui43/project/tiny-llm-zh/data/sft/firefly-train"
    tigerbot_path = "/home/huihui43/project/tiny-llm-zh/data/sft/tiger-sft"

    total_lines = process_bell_2m(bell_2m_path)
    print("bell 2m: ", len(total_lines))
    
    nlp_total_lines = process_nlp(nlp_total_path)
    print("nlp: ", len(nlp_total_lines))
    total_lines.extend(nlp_total_lines)
    
    tigerbot_total_lines = process_tigerbot_sft(tigerbot_path)
    print("tigerbot: ", len(tigerbot_total_lines))
    total_lines.extend(tigerbot_total_lines)

    print("all: ", len(total_lines))

    # 如果输出子文件夹不存在，则创建它
    output_subfolder = "data/sft_train"
    if not os.path.exists(output_subfolder):
        os.makedirs(output_subfolder)

    # 保存处理后的csv文件到对应的输出子文件夹
    output_file_path = os.path.join(output_subfolder, "sft_data_test.jsonl")
    # 将处理后的json对象写入新的jsonl文件
    with open(output_file_path, 'w') as outfile:
        for line in total_lines:
            outfile.write(line)


