import unittest, tempfile, os
from unittest.mock import patch
from pathlib import Path
import httpx, pymupdf
from finsight_pdf import app
from document_chat import store, retrieval

class ChatTest(unittest.IsolatedAsyncioTestCase):
    async def test_flow(self):
        def client():
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                base_url='http://testserver', headers={'x-finsight':'pdf'})
        root='/pdf-chat/docs'
        headers={'content-type':'application/pdf','x-filename':'Orbit%20Labs.pdf'}
        with tempfile.TemporaryDirectory() as tmp, patch.object(store,'HOME',Path(tmp)):
            async with client() as a, client() as b:
                self.assertIn('/pdf-chat',(await a.get('/')).text)
                for c in (a,b):
                    self.assertEqual((await c.get('/pdf-chat')).status_code,200)
                with pymupdf.open() as blank:
                    blank.new_page()
                    self.assertEqual((await a.post(root,headers=headers,content=blank.tobytes())).status_code,422)
                pdf=Path(__file__).with_name('Example report.pdf').read_bytes()
                r=await a.post(root,headers=headers,content=pdf)
                self.assertEqual(r.status_code,201,r.text)
                path=root+'/'+r.json()['id']
                page=path+'/pages/2'
                self.assertTrue((await a.get(page)).content.startswith(b'\x89PNG'))
                self.assertEqual((await b.get(page)).status_code,404)
                self.assertEqual((await b.delete(path)).status_code,404)
                async def ask(c=a,q='Operating income',**opts):
                    return await c.post(path+'/ask',json=dict(question=q,**opts))
                self.assertEqual((await ask(b)).status_code,404)
                self.assertEqual((await ask()).json()['sources'][0]['page'],2)
                self.assertFalse((await ask(q='balloons')).json()['sources'])
                with patch.dict(os.environ,OPENAI_API_KEY='test'),patch.object(retrieval,'generate') as gen:
                    gen.return_value=dict(answer='USD 12 million [1]',citations=[1])
                    self.assertEqual((await ask(ai=True)).json()['mode'],'AI answer')
                    gen.return_value=dict(answer='Unknown [99]',citations=[99])
                    self.assertEqual((await ask(ai=True)).json()['mode'],'Review evidence')
                self.assertEqual((await a.delete(path)).status_code,200)
                self.assertEqual((await a.get(page)).status_code,404)
if __name__=='__main__':
    unittest.main()
