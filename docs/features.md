# Каталог признаков

Одна строка соответствует паре запроса и объявления. BaseFull принимает 87 столбцов. T100 и T33 получают те же 87 и 199 столбцов из траекторий внутри дня. Ниже перечислены все 286 входных столбцов финальных моделей.

## BaseFull · 87 признаков

### Табличные и пользовательские (13)

Исходный pctr и его логит после ограничения вероятности, log1p цены и возраста, числовые коды категории и локации, доля просмотров в категории, отношение цены к пользовательской медиане, число просмотров объявления и давность 1/(1+часы). Остальные счётчики просмотров и давность просмотра категории логарифмируются.

`pctr`, `pctr_logit`, `log_price`, `log_age`, `category`, `location_id`, `user_logcat_view_share_7d`, `price_vs_user_logcat_median_7d`, `user_item_views_7d`, `uiv_recency`, `log_u_views_7d`, `log_lc_views_7d`, `log_lc_hrs`.

### Положение в выдаче (16)

Размер выдачи, статистики pctr по кандидатам, процентильный ранг, отклонения от медианы и максимума, отношение к максимуму. Для логита, логарифмов цены и возраста и отношения цены к пользовательской медиане добавляются относительные признаки. Суффикс qz означает z-оценку внутри search_id.

`q_size`, `pctr_qz`, `logit_qz`, `pctr_qrank`, `pctr_qmax_diff`, `pctr_qmed_diff`, `pctr_qratio_max`, `pctr_q_med`, `pctr_q_max`, `pctr_q_std`, `lp_qz`, `lp_qrank`, `lp_qmed_diff`, `la_qz`, `la_qrank`, `pvm_qz`.

### Лексика и взаимодействия (11)

Длины запроса и заголовка, относительная длина, флаг [скрыто], доля слов запроса в заголовке и Jaccard множеств слов после приведения к нижнему регистру и разбиения по пробелам. Добавляются z-оценки покрытий и произведения pctr на покрытие, давность просмотра объявления и долю просмотров в категории.

`q_len`, `t_len`, `t_len_qz`, `has_hidden`, `tok_cov_q`, `tok_jaccard`, `tok_cov_qz`, `tok_jac_qz`, `pctr_x_cov`, `pctr_x_uiv`, `pctr_x_lcshare`.

### Статические E5-сходства (5)

Для текста суммируются статические 64-мерные векторы токенов, затем результат нормируется по L2. Считаются косинусы заголовка с запросом и с центроидом остальных заголовков выдачи, в том числе со взвешиванием по pctr. Добавляются ранг и отступ от лучшего косинуса запроса.

`semantic_query_cosine`, `semantic_peer_cosine`, `semantic_pctr_weighted_peer_cosine`, `semantic_query_rank`, `semantic_query_gap_to_best`.

### ColBERT MaxSim и несовпадения (21)

Для 10 токенов запроса и 18 токенов заголовка строится матрица косинусов нормированных статических векторов. q2t_mean и q2t_min агрегируют лучший токен заголовка для каждого токена запроса, t2q_mean — среднее в обратном направлении. f1 — гармоническая комбинация средних, prec_minus_rec — t2q_mean минус q2t_mean. Head-признаки сравнивают первые слова с полными текстами или друг с другом. Числа извлекаются регулярным выражением. Флаг acc_mismatch отмечает слова об аксессуарах, дефектах или услугах в заголовке при их отсутствии в запросе. Для пяти сигналов добавляются ранг и z-оценка в выдаче.

`colbert_q2t_mean`, `colbert_q2t_min`, `colbert_t2q_mean`, `colbert_f1`, `colbert_prec_minus_rec`, `t_head_q_cos`, `q_head_t_cos`, `head_head_cos`, `num_match_ratio`, `num_mismatch_cnt`, `acc_mismatch`, `colbert_q2t_mean_q_z`, `colbert_q2t_mean_q_rank`, `colbert_q2t_min_q_z`, `colbert_q2t_min_q_rank`, `colbert_t2q_mean_q_z`, `colbert_t2q_mean_q_rank`, `colbert_f1_q_z`, `colbert_f1_q_rank`, `t_head_q_cos_q_z`, `t_head_q_cos_q_rank`.

### Соседи по исходному pctr (4)

Внутри запроса кандидаты сортируются по убыванию pctr. Вычисляются разности pctr с предыдущим и следующим кандидатом, отношение pctr к лидеру и отступ логарифма цены от цены лидера.

`rn_p_diff_prev`, `rn_p_diff_next`, `rn_p_ratio_top1`, `rn_lp_diff_top1`.

### История до текущего дня (17)

По item_id считаются число прошлых показов, частота target > 0 и средний gain target со сглаживанием к общему среднему с весом 5. Добавляются отличия от последнего pctr и log1p цены, флаг падения цены более чем на 1% и z-оценки трёх исторических сигналов в выдаче. По точному тексту запроса считаются число показов и средний gain с весом априорного среднего 20. Для категории и локации считаются сглаженные частоты target > 0 и target == 3, а также отношение числа положительных событий к сумме pctr с априорными добавками к числителю и знаменателю. Веса сглаживания — 50 и 100 соответственно.

`hist_item_imp`, `hist_item_clk_rate`, `hist_item_gain_mean`, `hist_item_pctr_diff`, `hist_item_price_ratio`, `hist_item_price_dropped`, `hist_query_imp`, `hist_query_gain_mean`, `hist_item_clk_rate_q_z`, `hist_item_gain_mean_q_z`, `hist_item_pctr_diff_q_z`, `hist_category_clk`, `hist_category_c3`, `hist_category_calib`, `hist_location_id_clk`, `hist_location_id_c3`, `hist_location_id_calib`.

## Траектории внутри дня · 199 признаков

Дельты используют исходный pctr, если явно не указана нормализация или логит. При отсутствии соседа дельты обычно остаются NaN, флаги наличия равны нулю. Текстовая семантика уже входит в BaseFull, поэтому опциональные сессионные E5-признаки отключены.

### Повторные показы объявления (54)

Все показы одного item_id за день упорядочены по item_age_days. При равном возрасте используется search_id. dp_next = pctr следующего показа минус текущий, dp_prev = текущий минус предыдущий, dl — аналог для логита. Интервалы в часах вычисляются по разности возрастов. Оконные максимумы используют до трёх следующих показов за 30 минут или 2 часа. Накопленные экстремумы включают текущий показ. Поправки c, med, z и rank сравнивают pctr, уже выраженный относительно своей выдачи. Пары выдач дают число общих переходов и поправку относительно медианы перехода при двух и более общих объявлениях.

`item_cnt_day`, `item_pos_day`, `item_pos_frac`, `item_pctr_mean_day`, `item_pctr_std_day`, `item_pctr_diff_mean`, `item_pctr_z_day`, `has_next`, `has_prev`, `has_next2`, `dp_next`, `dp_prev`, `dp_accel`, `dp_next2`, `dp_prev2`, `dp_next3`, `dp_next_ratio`, `dl_next`, `dl_prev`, `dp_c_next`, `dp_med_adj`, `dp_z_adj`, `dp_rank_adj`, `dl_c_next`, `next_q_pctr_mean_diff`, `next_q_pctr_med_diff`, `next_same_regime`, `dt_next_h`, `dt_prev_h`, `dt_next2_h`, `dp_next_rate`, `dp_prev_rate`, `dp_next_abs`, `dp_next_is_flat`, `dp_next_is_flat_fast`, `dp_next_is_tiny_neg`, `dp_future_max_30m`, `dp_future_max_2h`, `next_same_q`, `prev_same_q`, `next_same_ufp`, `prev_same_ufp`, `next_same_ub`, `dp_future_max`, `dp_future_min`, `dp_past_max`, `dp_past_min`, `pair_cnt_next`, `pair_med_dp_next`, `dp_pair_adj`, `dl_pair_adj`, `dp_pair_max_diff`, `pair_cnt_prev`, `dp_prev_pair_adj`.

### То же объявление и тот же текст запроса (2)

Изменение pctr и интервал до следующего показа в группе (item_id, query).

`sq_dp_next`, `sq_dt_next_h`.

### Траектории по совпадающему профилю истории (28)

Отпечаток ufp — хеш location_id, user_known, user_history_present, user_views_7d, user_logcat_views_7d и user_logcat_median_view_price_7d. Для ub используются первые четыре поля. u — траектория (ufp, item_id), uq добавляет точное совпадение query, ub использует широкий профиль. В этих группах признаки соседа требуют доступной истории. Оконные максимумы u используют до двух следующих показов. Совпадение отпечатков служит приближением пользовательского контекста.

`u_has_next`, `u_has_prev`, `u_item_cnt`, `u_dp_next`, `u_dp_prev`, `u_dp_accel`, `u_dp_next2`, `u_dp_next_ratio`, `u_dl_next`, `u_dp_c_next`, `u_dp_med_adj`, `u_dp_z_adj`, `u_dp_rank_adj`, `u_next_q_pctr_mean_diff`, `u_next_q_pctr_med_diff`, `u_dt_next_h`, `u_dt_prev_h`, `u_dp_next_rate`, `u_dp_future_max_30m`, `u_dp_future_max_2h`, `u_dp_future_max`, `u_dp_future_min`, `u_dp_pair_adj`, `uq_dp_next`, `uq_dt_next_h`, `ub_has_next`, `ub_dp_next`, `ub_dt_next_h`.

### Компоненты для запросов без истории (4)

Связь между запросами требует как минимум двух общих переходов объявлений менее чем за час при совпадении локации и user_known. Внутри связной компоненты и item_id вычисляются изменение pctr и время до следующего показа без истории. unified берёт значение u и при пропуске использует anon.

`anon_u_dp_next`, `anon_u_dt_next_h`, `unified_u_dp_next`, `unified_u_dt_next_h`.

### Соседние запросы в сессии (32)

Запросы с историей и доступным счётчиком времени сортируются по user_logcat_hours_since_view в группе ufp. Без счётчика ближайший следующий запрос выбирается среди переходов менее часа с двумя и более общими объявлениями: сначала по их числу, затем по медианному интервалу. Признаки описывают длину и позицию сессии, присутствие кандидата в предыдущей и четырёх следующих выдачах, доступные изменения pctr, долю общих кандидатов, совпадение текста и категории, лексическое покрытие соседнего запроса и цену относительно соседних выдач. Для jumped_peers каждый из двух сигналов dp_next и unified_u_dp_next ограничивается диапазоном [0, 0.2] с заменой пропуска на ноль. Вес соседа равен максимуму первого сигнала и удвоенного второго, если максимум превышает 0.008. Признак равен абсолютному отступу log1p цены от взвешенного среднего по другим кандидатам.

`sess_dt_next_h`, `sess_dt_prev_h`, `sess_pos`, `sess_len`, `sess_pos_frac`, `has_sess_next`, `has_sess_prev`, `in_sess_next`, `in_sess_next4_cnt`, `in_sess_prev`, `sess_next_dp`, `sess_next2_dp`, `sess_next3_dp`, `sess_next4_dp`, `sess_prev_dp`, `sess_next_max4_dp`, `sess_overlap_ratio_next`, `sess_overlap_ratio_prev`, `sess_next_dp_adj`, `sess_next_dp_flat`, `sess_disappeared_same_q`, `sess_next_same_q`, `sess_prev_same_q`, `sess_next_same_cat`, `title_next_q_ov`, `title_prev_q_ov`, `title_next_q_ov_gain`, `price_in_next_sess_rng`, `log_price_vs_next_sess_med`, `log_price_vs_next_sess_med_abs`, `log_price_vs_prev_sess_med`, `log_price_dist_to_jumped_peers`.

### Относительный контекст выдачи (62)

Для 17 перечисленных ниже сигналов вычисляются процентильный ранг, z-оценка и отступ от максимума внутри выдачи с заменой NaN на ноль перед расчётом. Для пяти сигналов дополнительно вычисляется отступ от второго значения в порядке убывания, включая повторы максимума. Признаки с префиксом q_ агрегируют соседей и скачки по выдаче.

`dp_next_q_rank`, `dp_next_q_z`, `dp_next_q_gap_max`, `dp_pair_adj_q_rank`, `dp_pair_adj_q_z`, `dp_pair_adj_q_gap_max`, `dp_med_adj_q_rank`, `dp_med_adj_q_z`, `dp_med_adj_q_gap_max`, `u_dp_next_q_rank`, `u_dp_next_q_z`, `u_dp_next_q_gap_max`, `u_dp_pair_adj_q_rank`, `u_dp_pair_adj_q_z`, `u_dp_pair_adj_q_gap_max`, `u_dp_med_adj_q_rank`, `u_dp_med_adj_q_z`, `u_dp_med_adj_q_gap_max`, `unified_u_dp_next_q_rank`, `unified_u_dp_next_q_z`, `unified_u_dp_next_q_gap_max`, `sess_next_dp_q_rank`, `sess_next_dp_q_z`, `sess_next_dp_q_gap_max`, `sess_next_dp_adj_q_rank`, `sess_next_dp_adj_q_z`, `sess_next_dp_adj_q_gap_max`, `sess_next_max4_dp_q_rank`, `sess_next_max4_dp_q_z`, `sess_next_max4_dp_q_gap_max`, `dp_future_max_q_rank`, `dp_future_max_q_z`, `dp_future_max_q_gap_max`, `dp_future_max_30m_q_rank`, `dp_future_max_30m_q_z`, `dp_future_max_30m_q_gap_max`, `u_dp_future_max_30m_q_rank`, `u_dp_future_max_30m_q_z`, `u_dp_future_max_30m_q_gap_max`, `dl_next_q_rank`, `dl_next_q_z`, `dl_next_q_gap_max`, `item_pctr_diff_mean_q_rank`, `item_pctr_diff_mean_q_z`, `item_pctr_diff_mean_q_gap_max`, `sq_dp_next_q_rank`, `sq_dp_next_q_z`, `sq_dp_next_q_gap_max`, `uq_dp_next_q_rank`, `uq_dp_next_q_z`, `uq_dp_next_q_gap_max`, `dp_next_gap_2nd`, `u_dp_next_gap_2nd`, `u_dp_med_adj_gap_2nd`, `unified_u_dp_next_gap_2nd`, `sess_next_max4_dp_gap_2nd`, `q_has_next_frac`, `q_u_has_next_frac`, `q_dp_next_max`, `q_u_dp_next_max`, `q_sess_dp_max`, `q_flat_fast_frac`.

### Точные и малые изменения pctr (10)

exact_zero означает абсолютное изменение меньше 10⁻⁶ при доступном соседе. sub5e4_fast означает изменение меньше 0.0005 менее чем за час. dt_tiny означает следующий показ менее чем через 0.002 часа. Доли вычисляются по кандидатам текущей выдачи.

`dp_next_exact_zero`, `u_dp_next_exact_zero`, `dp_prev_exact_zero`, `u_dp_prev_exact_zero`, `dp_next_sub5e4_fast`, `u_dp_next_sub5e4_fast`, `dp_next_dt_tiny`, `u_dp_next_dt_tiny`, `q_exact_zero_frac`, `q_u_exact_zero_frac`.

### Дневные агрегаты объявления (7)

Максимальный следующий скачок pctr, число скачков больше 0.015, доли скачков и почти нулевых изменений. Знаменатель долей — max(число показов − 1, 1). Агрегаты используют все наблюдаемые показы объявления внутри дня.

`item_day_max_dp`, `item_day_u_max_dp`, `item_day_jump_cnt`, `item_day_u_jump_cnt`, `item_day_jump_rate`, `item_day_exact_zero_rate`, `item_day_max_dp_q_z`.
