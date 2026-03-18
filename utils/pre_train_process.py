import json
import os
import glob
import numpy as np
from tqdm import tqdm
from chatglm3_tokenizer.tokenization_chatglm import ChatGLMTokenizer
import pandas as pd
from datasets import load_from_disk

PATH_PREFIX = "../data/pre_train/"

def process_wiki_clean(dataset_path, tokenizer):
    """ https://huggingface.co/datasets/pleisto/wikipedia-cn-20230720-filtered
    """
    dataset = load_from_disk(dataset_path)
    all_tokens = []
    for line in tqdm(dataset['train']):
        text = line['completion']
        tokens = tokenizer.encode(text, add_special_tokens=False)
        tokens.append(tokenizer.special_tokens['<eos>'])
        if len(tokens) > 5:
            all_tokens += tokens
    arr = np.array(all_tokens, dtype=np.uint16)
    output_file_path = dataset_path + '.bin'
    with open(output_file_path, 'wb') as f:
        f.write(arr.tobytes())
        
def process_webnovel(dataset_path, tokenizer):
    dataset = load_from_disk(dataset_path)
    all_tokens = []
    total_len = 0
    file_idx = 0
    for line in tqdm(dataset['train']):
        text = line['text']
        tokens = tokenizer.encode(text, add_special_tokens=False)
        tokens.append(tokenizer.special_tokens['<eos>'])
        if len(tokens) > 5:
            all_tokens += tokens
            total_len += len(text)
        
        if total_len >= 10000000:
            arr = np.array(all_tokens, dtype=np.uint16)
            output_file_path = PATH_PREFIX + "webnovel_" + str(file_idx) + '.bin'
            with open(output_file_path, 'wb') as f:
                f.write(arr.tobytes())
            del arr
            
            all_tokens = []
            total_len = 0
            file_idx += 1
            
    if len(all_tokens) > 0:
        arr = np.array(all_tokens, dtype=np.uint16)
        output_file_path = PATH_PREFIX + "webnovel_" + str(file_idx) + '.bin'
        with open(output_file_path, 'wb') as f:
            f.write(arr.tobytes())
        del arr
                    
def process_tigerbot_wiki(dataset_path, tokenizer):
    """ https://huggingface.co/datasets/TigerResearch/tigerbot-wiki-plugin
    """
    dataset = load_from_disk(dataset_path)
    all_tokens = []
    for line in tqdm(dataset['train']):
        text = line['text']
        tokens = tokenizer.encode(text, add_special_tokens=False)
        tokens.append(tokenizer.special_tokens['<eos>'])
        if len(tokens) > 5:
            all_tokens += tokens
    arr = np.array(all_tokens, dtype=np.uint16)
    output_file_path = dataset_path + '.bin'
    with open(output_file_path, 'wb') as f:
        f.write(arr.tobytes())
                    
def process_tigerbot_part(dataset_path, tokenizer):
    """ https://huggingface.co/datasets/TigerResearch/pretrain_zh
    """
    dataset = load_from_disk(dataset_path)
    all_tokens = []
    total_len = 0
    file_idx = 7
    for line in tqdm(dataset['train']):
        text = line['content']
        tokens = tokenizer.encode(text, add_special_tokens=False)
        tokens.append(tokenizer.special_tokens['<eos>'])
        if len(tokens) > 5:
            all_tokens += tokens
            total_len += len(tokens)

        total_len += len(text)
        if total_len > 10000000:
            arr = np.array(all_tokens, dtype=np.uint16)
            output_file_path = PATH_PREFIX + "tigerbot_part_" + str(file_idx) + '.bin'
            with open(output_file_path, 'wb') as f:
                f.write(arr.tobytes())

            all_tokens = []
            total_len = 0
            file_idx += 1
            
    if len(all_tokens) > 0:
        arr = np.array(all_tokens, dtype=np.uint16)
        output_file_path = PATH_PREFIX + "tigerbot_part_" + str(file_idx) + '.bin'
        with open(output_file_path, 'wb') as f:
            f.write(arr.tobytes())
                    
def process_zhihu(dataset_path, tokenizer):
    """ https://huggingface.co/datasets/wangrui6/Zhihu-KOL
    """
    dataset = load_from_disk(dataset_path)
    all_tokens = []
    for line in tqdm(dataset['train']):
        text = line['RESPONSE']
        tokens = tokenizer.encode(text, add_special_tokens=False)
        tokens.append(tokenizer.special_tokens['<eos>'])
        if len(tokens) > 5:
            all_tokens += tokens
    arr = np.array(all_tokens, dtype=np.uint16)
    output_file_path = PATH_PREFIX + "zhihu.bin"
    with open(output_file_path, 'wb') as f:
        f.write(arr.tobytes())

def process_baidu_baike(dataset_path, tokenizer):
    """ https://huggingface.co/datasets/xuqinyang/BaiduBaike-5.63M
    """
    dataset = load_from_disk(dataset_path)
    BATCH_SIZE = 1000000

    cnt = 0
    batch_cnt = 0
    token = 0
    doc_ids = []

    for line in tqdm(dataset['train']):
        text = ''
        try:
            text += line['title']+'：' + line['summary']
        except:
            pass
        for per in line['sections']:
            text += per['title']+'：'+per['content']+'。'
        text_id = tokenizer.encode(text, add_special_tokens=False)
        text_id.append(tokenizer.special_tokens['<eos>'])
        if len(text_id) > 5:
            doc_ids += text_id
        cnt += 1
        if cnt % BATCH_SIZE==0:
            batch_cnt += 1
            arr = np.array(doc_ids, dtype=np.uint16)
            doc_ids=[]
            print('cnt:',cnt,'arr_shape:',arr.shape)
            with open('./baidubaike_563w_{}.bin'.format(batch_cnt),'wb') as f2:
                f2.write(arr.tobytes())
            del arr

    if doc_ids:
        batch_cnt += 1
        arr = np.array(doc_ids, dtype=np.uint16)
        print('cnt:',cnt,'arr_shape:',arr.shape)
        with open('./baidubaike_563w_{}.bin'.format(batch_cnt),'wb') as f:
            f.write(arr.tobytes())

def merge_bin(data_dir: str):
    """ 合并指定目录中所有的bin文件
    """
    bin_files = sorted(glob.glob(os.path.join(data_dir, '*.bin')))
    print(f'Found {len(bin_files)} bin files in {data_dir}')
    
    data_arr = []
    for data_path in tqdm(bin_files, desc='Merging bin files'):
        with open(data_path, 'rb') as f:
            data = np.fromfile(f, dtype=np.uint16)
            data_arr.append(data)
    
    arr = np.concatenate(data_arr)
    print(f'Merged array shape: {arr.shape}')
    output_path = os.path.join(data_dir, 'merged.bin')
    with open(output_path, 'wb') as f:
        f.write(arr.tobytes())
    print(f'Merged data saved to: {output_path}')
    
if __name__=="__main__":
    tokenizer = ChatGLMTokenizer(vocab_file='./chatglm3_tokenizer/tokenizer.model')
    
    #process_wiki_clean("../data/pre_train/wikipedia-cn-20230720-filtered", tokenizer)
    #process_zhihu("../data/pre_train/Zhihu-KOL", tokenizer)
    #process_webnovel("../data/pre_train/webnovel-chinese", tokenizer)
    #process_tigerbot_part("../data/pre_train/tiger-bot", tokenizer)
    #process_baidu_baike('corpus/pre_train/baidubaike/563w_baidubaike.json', tokenizer)

    merge_bin(PATH_PREFIX)