
import os
import re
import glob

def find_sacga_file():
    """查找sacga.py文件"""

    if os.path.exists('sacga.py'):
        return 'sacga.py'
    

    if os.path.exists('../sacga.py'):
        return '../sacga.py'
    

    for root, dirs, files in os.walk('.'):
        for file in files:
            if file == 'sacga.py':
                return os.path.join(root, file)
    

    files = glob.glob('**/sacga.py', recursive=True)
    if files:
        return files[0]
    
    return None

def fix_critic_calls():

    sacga_path = find_sacga_file()
    
    if not sacga_path:
        print("❌ 未找到sacga.py文件！")
        print("请确保你在正确的目录中运行此脚本，或者手动修复。")
        return False
    
    print(f"✓ 找到文件: {sacga_path}")
    

    try:
        with open(sacga_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        return False
    

    backup_path = sacga_path.replace('.py', '_backup.py')
    try:
        with open(backup_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✓ 备份文件已保存: {backup_path}")
    except Exception as e:
        print(f"⚠️  备份失败: {e}")
    

    patterns_and_replacements = [

        (r'(\s+)next_q1 = self\.target_critic1\(([^)]+)\)',
         r'\1next_q1, _ = self.target_critic1(\2)'),
        (r'(\s+)next_q2 = self\.target_critic2\(([^)]+)\)',
         r'\1next_q2, _ = self.target_critic2(\2)'),
        

        (r'(\s+)current_q1 = self\.critic1\(([^)]+)\)',
         r'\1current_q1, _ = self.critic1(\2)'),
        (r'(\s+)current_q2 = self\.critic2\(([^)]+)\)',
         r'\1current_q2, _ = self.critic2(\2)'),
        

        (r'(\s+)q1_pi = self\.critic1\(([^)]+)\)',
         r'\1q1_pi, _ = self.critic1(\2)'),
        (r'(\s+)q2_pi = self\.critic2\(([^)]+)\)',
         r'\1q2_pi, _ = self.critic2(\2)'),
    ]
    
    original_content = content
    changes_made = 0
    
    for pattern, replacement in patterns_and_replacements:
        new_content = re.sub(pattern, replacement, content)
        if new_content != content:
            changes_made += 1
            content = new_content
    
    if changes_made == 0:
        print("⚠️  没有找到需要修复的代码，可能已经修复过了")
        return True
    

    try:
        with open(sacga_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✓ 修复了 {changes_made} 处Critic调用")
        print(f"✓ 修复后的文件已保存: {sacga_path}")
        return True
    except Exception as e:
        print(f"❌ 写入文件失败: {e}")
        return False

if __name__ == "__main__":
    print("=== SAC Critic调用修复工具 ===")
    success = fix_critic_calls()
    if success:
        print("✅ 修复完成！")
    else:
        print("❌ 修复失败，请手动修复")