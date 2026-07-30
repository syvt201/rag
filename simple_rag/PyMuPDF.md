| Đối tượng  | Thuộc tính/phương thức | Mục đích                |
| ---------- | ---------------------- | ----------------------- |
| `Document` | `page_count`           | Số trang                |
| `Document` | `metadata`             | Metadata                |
| `Document` | `get_toc()`            | Mục lục                 |
| `Document` | `load_page()`          | Lấy page                |
| `Page`     | `number`               | Số trang                |
| `Page`     | `rect`                 | Kích thước trang        |
| `Page`     | `get_text("text")`     | Plain text              |
| `Page`     | `get_text("blocks")`   | Text block + bbox       |
| `Page`     | `get_text("words")`    | Word + bbox             |
| `Page`     | `get_text("dict")`     | Block, line, span, font |
| `Page`     | `find_tables()`        | Phát hiện bảng          |
| `Page`     | `search_for()`         | Tìm text                |
| `Page`     | `get_pixmap()`         | Render trang thành ảnh  |
| `Page`     | `get_images()`         | Danh sách ảnh           |
| `Page`     | `get_drawings()`       | Đường kẻ và shape       |
