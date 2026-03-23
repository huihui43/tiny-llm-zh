from datasets import load_dataset

# pre-train
wiki_path = "0xDing/wikipedia-cn-20230720-filtered"
baike_path = "xuqinyang/BaiduBaike-5.63M"
zhihu_path = "wangrui6/Zhihu-KOL"
webnovel = "wdndev/webnovel-chinese"
tiger = "TigerResearch/pretrain_zh"

# sft
belle = "BelleGroup/train_2M_CN"
firefly = "YeungNLP/firefly-train-1.1M"
tiger_sft = "TigerResearch/sft_zh"

ds = load_dataset(tiger_sft)

save_path = './data/sft/tiger-sft'
ds.save_to_disk(save_path)