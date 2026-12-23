PRAGMA foreign_keys = ON;

INSERT OR IGNORE INTO papers
(id, title, publication_year, source_file, page_count)
VALUES
(1, 'Attention Is All You Need', 2017, 'attention_is_all_you_need.pdf', 11),
(2, 'Dense Passage Retrieval for Open-Domain Question Answering', 2020, 'dense_passage_retrieval.pdf', 13),
(3, 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks', 2020, 'rag_neurips_2020.pdf', 16);

INSERT OR IGNORE INTO authors (id, full_name)
VALUES
(1, 'Ashish Vaswani'),
(2, 'Noam Shazeer'),
(3, 'Niki Parmar'),
(4, 'Jakob Uszkoreit'),
(5, 'Llion Jones'),
(6, 'Aidan N. Gomez'),
(7, 'Illia Polosukhin'),
(8, 'Lukasz Kaiser'),
(9, 'Vladimir Karpukhin'),
(10, 'Barlas Oguz'),
(11, 'Sewon Min'),
(12, 'Patrick Lewis'),
(13, 'Ledell Wu'),
(14, 'Sergey Edunov'),
(15, 'Danqi Chen'),
(16, 'Wen-tau Yih'),
(17, 'Ethan Perez'),
(18, 'Aleksandra Piktus'),
(19, 'Fabio Petroni'),
(20, 'Naman Goyal'),
(21, 'Heinrich Kuttler'),
(22, 'Mike Lewis'),
(23, 'Tim Rocktaschel'),
(24, 'Sebastian Riedel'),
(25, 'Douwe Kiela');

INSERT OR IGNORE INTO paper_authors
(paper_id, author_id, author_order)
VALUES
(1, 1, 1),
(1, 2, 2),
(1, 3, 3),
(1, 4, 4),
(1, 5, 5),
(1, 6, 6),
(1, 7, 7),
(1, 8, 8),

(2, 9, 1),
(2, 10, 2),
(2, 11, 3),
(2, 12, 4),
(2, 13, 5),
(2, 14, 6),
(2, 15, 7),
(2, 16, 8),

(3, 12, 1),
(3, 17, 2),
(3, 18, 3),
(3, 19, 4),
(3, 9, 5),
(3, 20, 6),
(3, 21, 7),
(3, 22, 8),
(3, 16, 9),
(3, 23, 10),
(3, 24, 11),
(3, 25, 12);
