"""Python標準ライブラリだけで、配布用HTMLにモデルと実行環境を埋め込む。"""
from pathlib import Path
import gzip
import base64
import html

web = Path(__file__).resolve().parent
root = web.parent

def b64(data):
    return base64.b64encode(data).decode('ascii')

def text(path):
    return path.read_text(encoding='utf-8')

tpl = text(web/'ui.html')
licenses = ['onnxruntime.txt','torchvision.txt','ThirdPartyNotices.txt']
notice = '\n\n'.join(text(root/'licenses'/n) for n in licenses)
tpl = tpl.replace('__LICENSE__',html.escape(notice,quote=False))
tpl = tpl.replace('__PYTHON__',html.escape(text(root/'first396.py'),quote=False))
for key,name in [('NIGIRI','Sushi_edokyo'),('RAMEN','Ramen_fuku'),('SASHIMI','sashimi')]:
    contents = (root/'samples'/(name+'.jpg')).read_bytes()
    tpl = tpl.replace('__'+key+'__','data:image/jpeg;base64,'+b64(contents))
ort = text(web/'ort.wasm.min.js').split('//# sourceMappingURL')[0]
tpl = tpl.replace('<script>\n__JS__','<script>\n'+ort+'\n</script>\n<script>\n'+text(web/'app.js'))
for code,path in [('WASM',web/'ort-wasm-simd-threaded.wasm'),
                  ('MODEL',root/'sushi.onnx'),('SMALL',root/'compact/student.onnx')]:
    compressed = gzip.compress(path.read_bytes(),compresslevel=3,mtime=0)
    tpl = tpl.replace('__'+code+'__',b64(compressed))
tpl = tpl.replace('__MJS__',b64((web/'ort-wasm-simd-threaded.mjs').read_bytes()))
out = root/'sushi-v2.html'
out.write_bytes(tpl.encode('utf-8'))
print(out)
