"""
测试脚本：加载并测试 sft_tiny_llm_92m_epoch1 模型
"""

import sys
import os

# 将当前目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
# 直接导入，避免复杂的包导入问题
import train.modeling_tinyllm as modeling_tinyllm

# 创建别名
TinyllmForCausalLM = modeling_tinyllm.TinyllmForCausalLM

from transformers.generation.utils import GenerationConfig
from utils.chatglm3_tokenizer.tokenization_chatglm import ChatGLMTokenizer


def load_model_and_tokenizer(model_path: str):
    """加载模型和tokenizer"""
    print(f"正在加载模型: {model_path}")
    
    # 使用from_pretrained方法加载模型
    model = TinyllmForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    # 设置为评估模式
    model.eval()
    
    # 如果有GPU，移动到GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        model = model.to(device)
    print(f"模型已移动到设备: {device}")
    
    # 加载tokenizer
    tokenizer_path = "utils/chatglm3_tokenizer"
    print(f"正在加载tokenizer: {tokenizer_path}")
    tokenizer = ChatGLMTokenizer(vocab_file=os.path.join(tokenizer_path, "tokenizer.model"))
    
    return model, tokenizer


def test_text_generation(model, tokenizer, prompt: str, max_new_tokens: int = 100):
    """测试文本生成"""
    print(f"\n{'='*60}")
    print(f"测试提示词: {prompt}")
    print(f"{'='*60}")
    
    # 构造输入
    # 这里使用简单的格式，不使用chat格式
    input_text = prompt
    
    # Tokenize
    inputs = tokenizer(input_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    
    print(f"输入token数量: {input_ids.shape[1]}")
    print(f"输入解码: {tokenizer.decode(input_ids[0])}")
    
    # 生成配置
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    
    # 生成文本
    print("\n开始生成...")
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
        )
    
    # 解码生成的文本
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    print(f"\n生成结果:")
    print(f"{'-'*60}")
    print(generated_text)
    print(f"{'-'*60}")
    
    # 只输出新生成的部分
    generated_only = tokenizer.decode(generated_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
    print(f"\n新生成的文本:")
    print(f"{'-'*60}")
    print(generated_only)
    print(f"{'-'*60}")


def test_chat_format(model, tokenizer, messages: list, max_new_tokens: int = 200):
    """测试chat格式"""
    print(f"\n{'='*60}")
    print(f"测试对话格式")
    print(f"{'='*60}")
    
    # 使用模型的chat方法
    try:
        response = model.chat(
            tokenizer=tokenizer,
            messages=messages,
            system="你是由wdndev开发的个人助手。",
            stream=False,
            generation_config=GenerationConfig(
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            )
        )
        
        print(f"\n生成结果:")
        print(f"{'-'*60}")
        print(response)
        print(f"{'-'*60}")
        
    except Exception as e:
        print(f"chat方法调用失败: {e}")
        print("使用简单的文本生成方式...")


def main():
    """主函数"""
    # 模型路径
    model_path = "/home/huihui43/project/tiny-llm-zh/outputs/ckpt/sft_tiny_llm_92m_epoch1/last_sft_model"
    
    # 加载模型和tokenizer
    model, tokenizer = load_model_and_tokenizer(model_path)
    
    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    # 测试1: 简单的文本补全
    print("\n" + "="*80)
    print("测试1: 简单文本补全")
    print("="*80)
    test_text_generation(model, tokenizer, "1+1=", max_new_tokens=50)
    
    # 测试2: 问答
    print("\n" + "="*80)
    print("测试2: 问答")
    print("="*80)
    test_text_generation(model, tokenizer, "介绍一下人工智能", max_new_tokens=100)
    
    # 测试3: Chat格式
    print("\n" + "="*80)
    print("测试3: Chat格式")
    print("="*80)
    messages = [
        {"role": "user", "content": "你好，请介绍一下你自己"}
    ]
    test_chat_format(model, tokenizer, messages, max_new_tokens=150)
    
    print("\n" + "="*80)
    print("测试完成!")
    print("="*80)


if __name__ == "__main__":
    main()