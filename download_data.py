from datasets import load_dataset

wiki_path = "0xDing/wikipedia-cn-20230720-filtered"
baike_path = "xuqinyang/BaiduBaike-5.63M"
zhihu_path = "wangrui6/Zhihu-KOL"
webnovel = "wdndev/webnovel-chinese"
tiger = "TigerResearch/pretrain_zh"

ds = load_dataset(tiger)

save_path = './data/tiger-bot'
ds.save_to_disk(save_path)