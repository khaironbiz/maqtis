# Dokumentasi OpenAPI & Swagger — MAQTIS Prediction API

Dokumentasi OpenAPI 3.1 untuk **MAQTIS Prediction API** tersedia secara otomatis (interaktif) saat server berjalan, dan juga diekspor dalam bentuk file statis untuk diimpor ke Swagger Editor, Postman, atau Insomnia.

## 1. Mengakses Swagger UI Interaktif

Jalankan server API:

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Lalu buka salah satu URL berikut di browser:

| Halaman | URL | Kegunaan |
| :--- | :--- | :--- |
| **Swagger UI** | `http://127.0.0.1:8000/docs` | Dokumentasi interaktif & tombol **Try it out** langsung dari browser |
| **ReDoc** | `http://127.0.0.1:8000/redoc` | Tampilan dokumentasi API gaya referensi tiga kolom |
| **OpenAPI JSON** | `http://127.0.0.1:8000/openapi.json` | Spesifikasi OpenAPI 3.1 dinamis |

## 2. Autentikasi di Swagger UI

Jika `API_KEY` diisi pada file `.env`:
1. Buka `http://127.0.0.1:8000/docs`.
2. Klik tombol **Authorize** di kanan atas.
3. Isi salah satu skema:
   - `APIKeyHeader`: masukkan nilai `API_KEY` (akan dikirim sebagai header `X-API-Key`), **atau**
   - `HTTPBearer`: masukkan nilai `API_KEY` (akan dikirim sebagai header `Authorization: Bearer <token>`).
4. Jika `API_KEY` di `.env` kosong, seluruh endpoint dapat langsung dicoba tanpa autentikasi.

## 3. File Spesifikasi OpenAPI Statis

File spesifikasi statis tersedia di repository:
- [docs/openapi.json](./openapi.json)
- [docs/openapi.yaml](./openapi.yaml)

Untuk memperbarui kedua file tersebut setelah mengubah schema atau endpoint di [src/api/schemas.py](../src/api/schemas.py) atau [src/api/app.py](../src/api/app.py):

```powershell
.venv\Scripts\python.exe -m src.api.openapi
```
