# Preprocessing

Bu sprint ham feature preprocessing eğitimi yapmadı.
Mevcut arkadaş/Tunahan OOF prediction artefaktları prediction-level olarak okundu.
`dataset`, `fold`, `Variant_ID`, `y_true` anahtarlarıyla frozen holdout splitine bağlandı.
Threshold, blend, stack ve guard kararları sadece `dev` split üzerinde seçildi.
`holdout` split yalnız final ölçüm için kullanıldı.
