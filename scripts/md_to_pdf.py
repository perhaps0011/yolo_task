#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""将实验报告 Markdown 转换为 PDF"""

import markdown
import sys
import re
from pathlib import Path

def md_to_pdf(md_path: str, pdf_path: str = None):
    """将 Markdown 文件转换为 PDF"""
    md_path = Path(md_path)
    if not pdf_path:
        pdf_path = md_path.with_suffix('.pdf')

    # 读取 Markdown
    content = md_path.read_text(encoding='utf-8')

    # 提取标题用于 PDF 元数据
    title_match = re.search(r'^# (.+)', content)
    title = title_match.group(1) if title_match else '实验报告'

    # 转换为 HTML
    html_body = markdown.markdown(
        content,
        extensions=['tables', 'fenced_code', 'codehilite', 'nl2br'],
        extension_configs={
            'codehilite': {
                'css_class': 'highlight',
            }
        }
    )

    # 完整 HTML + CSS 样式
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
    @page {{
        size: A4;
        margin: 2.5cm 2cm;
    }}
    body {{
        font-family: 'Times New Roman', 'SimSun', serif;
        font-size: 12pt;
        line-height: 1.6;
        color: #1a1a1a;
        max-width: 210mm;
        margin: 0 auto;
        padding: 20px;
    }}
    h1 {{
        font-size: 22pt;
        text-align: center;
        margin-bottom: 30px;
        border-bottom: 2px solid #333;
        padding-bottom: 10px;
    }}
    h2 {{
        font-size: 16pt;
        margin-top: 25px;
        border-bottom: 1px solid #ccc;
        padding-bottom: 5px;
    }}
    h3 {{
        font-size: 14pt;
        margin-top: 20px;
    }}
    h4 {{
        font-size: 12pt;
        margin-top: 15px;
    }}
    table {{
        border-collapse: collapse;
        width: 100%;
        margin: 15px 0;
        font-size: 10pt;
    }}
    th, td {{
        border: 1px solid #666;
        padding: 6px 10px;
        text-align: left;
    }}
    th {{
        background-color: #f0f0f0;
        font-weight: bold;
    }}
    tr:nth-child(even) {{
        background-color: #fafafa;
    }}
    code {{
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 9pt;
        background-color: #f5f5f5;
        padding: 1px 4px;
        border-radius: 3px;
    }}
    pre {{
        background-color: #f5f5f5;
        border: 1px solid #ddd;
        border-radius: 4px;
        padding: 12px;
        overflow-x: auto;
        font-size: 9pt;
        line-height: 1.4;
    }}
    pre code {{
        background: none;
        padding: 0;
        border: none;
    }}
    blockquote {{
        border-left: 3px solid #999;
        margin: 10px 0;
        padding: 5px 15px;
        color: #555;
    }}
    hr {{
        border: none;
        border-top: 1px solid #ccc;
        margin: 25px 0;
    }}
    ul, ol {{
        padding-left: 25px;
    }}
    p {{
        margin: 8px 0;
        text-align: justify;
    }}
    img {{
        max-width: 100%;
        height: auto;
        display: block;
        margin: 10px auto;
    }}
    /* 表格内图片（并排对比） */
    td img {{
        max-width: 280px;
        max-height: 220px;
        width: auto;
        height: auto;
        object-fit: contain;
    }}
    /* 独立展示的大图（数据集概览等） */
    p img {{
        max-width: 90%;
        border: 1px solid #ddd;
        border-radius: 4px;
        padding: 4px;
    }}
    .highlight {{
        background-color: #f5f5f5;
    }}
    @media print {{
        body {{
            padding: 0;
        }}
        pre {{
            page-break-inside: avoid;
        }}
        table {{
            page-break-inside: avoid;
        }}
        h2, h3 {{
            page-break-after: avoid;
        }}
    }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

    # 保存 HTML 文件
    html_path = md_path.with_suffix('.html')
    html_path.write_text(html, encoding='utf-8')
    print(f"HTML 已保存: {html_path}")

    # 尝试用 pdfkit 转 PDF
    try:
        import pdfkit
        pdfkit.from_string(html, str(pdf_path), options={
            'page-size': 'A4',
            'margin-top': '25mm',
            'margin-right': '20mm',
            'margin-bottom': '25mm',
            'margin-left': '20mm',
            'encoding': 'UTF-8',
            'enable-local-file-access': None,
        })
        print(f"PDF 已保存: {pdf_path}")
        return
    except ImportError:
        print("pdfkit 不可用，尝试其他方法...")
    except Exception as e:
        print(f"pdfkit 转换失败: {e}，尝试其他方法...")

    # 尝试用 weasyprint
    try:
        from weasyprint import HTML
        HTML(string=html).write_pdf(str(pdf_path))
        print(f"PDF 已保存: {pdf_path}")
        return
    except ImportError:
        pass
    except Exception as e:
        print(f"weasyprint 转换失败: {e}")

    # 尝试用 Edge headless 模式（Windows 自带）
    import platform
    if platform.system() == 'Windows':
        edge_candidates = [
            r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
            r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
        ]
        for edge_path in edge_candidates:
            if Path(edge_path).exists():
                abs_html = str(html_path.resolve())
                abs_pdf = str(Path(pdf_path).resolve())
                import subprocess
                cmd = [edge_path, '--headless', '--disable-gpu',
                       f'--print-to-pdf={abs_pdf}', abs_html]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if Path(pdf_path).exists() and Path(pdf_path).stat().st_size > 1000:
                    print(f"PDF 已保存: {pdf_path}")
                    return
                else:
                    print(f"Edge 转换失败，尝试其他方法...")

    # 都不行，提示用户
    print(f"\n未找到 PDF 转换引擎。请用浏览器打开以下 HTML 文件，")
    print(f"然后按 Ctrl+P → 选择「另存为 PDF」→ 保存：")
    print(f"  {html_path}")
    print(f"\n或者手动安装转换工具：")
    print(f"  pip install weasyprint    # 方式一")
    print(f"  pip install pdfkit        # 方式二（需要 wkhtmltopdf）")

    return 1

if __name__ == '__main__':
    md_file = sys.argv[1] if len(sys.argv) > 1 else "实验报告.md"
    sys.exit(md_to_pdf(md_file))
