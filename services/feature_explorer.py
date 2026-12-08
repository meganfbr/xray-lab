import numpy as np
import streamlit as st
from PIL import Image
from services.inference import MODEL, load_model, preprocess_vgg16
from services.explainability import backbone, imagenet_base


def activation_pair(image, layer):
    import tensorflow as tf
    x = preprocess_vgg16(image)
    arrays = []
    for base in (imagenet_base(), backbone(load_model(MODEL))):
        graph = tf.keras.Model(base.inputs, base.get_layer(layer).output)
        a = np.asarray(graph(x, training=False)[0], dtype=np.float32)
        if a.ndim != 3 or not np.isfinite(a).all():
            raise ValueError('Tensor aktivasi tidak valid.')
        arrays.append(a)
    if arrays[0].shape != arrays[1].shape:
        raise ValueError('Ukuran tensor kedua model berbeda.')
    return tuple(arrays)


def stats(a, b):
    d = np.abs(a-b)
    return float(d.mean(dtype=np.float64)), float(d.max()), bool(np.allclose(a,b,atol=1e-5,rtol=1e-5))


def gray(a, lo, hi):
    return np.rint(np.clip((a-lo)/max(hi-lo,1e-12),0,1)*255).astype(np.uint8)


def preview(a, size=256):
    return Image.fromarray(a).resize((size,size),Image.Resampling.NEAREST)


def panels(a,b):
    lo=min(float(a.min()),float(b.min()),0.)
    hi=max(float(a.max()),float(b.max()),0.)
    d=np.abs(b-a); peak=float(d.max())
    for col,title,pixels in zip(st.columns(3),['Bobot ImageNet','Model final','Difference Map'],[gray(a,lo,hi),gray(b,lo,hi),gray(d,0.,peak)]):
        with col:
            st.markdown(f'<div class="panel-label">{title}</div>',unsafe_allow_html=True)
            st.image(preview(pixels),width='stretch')
    st.caption(f'Skala bersama aktivasi: [{lo:.6g}, {hi:.6g}]. Skala Difference Map: [0, {peak:.6g}]. Putih berarti nilai tinggi pada skala masing-masing; hitam berarti rendah/nol.')
    mae,mx,_=stats(a,b)
    c1,c2=st.columns(2)
    c1.metric('Rata-rata selisih absolut',f'{mae:.6g}')
    c2.metric('Selisih maksimum absolut',f'{mx:.6g}')


def render_explorer(image, image_key):
    st.header('Eksplorasi Block')
    st.write('Bandingkan aktivasi dari gambar yang sedang diuji pada VGG16 ImageNet dan model final. Pilihan visualisasi tidak mengubah prediksi.')
    block=st.radio('Pilih Block VGG16',[1,2,3,4,5],index=4,horizontal=True,format_func=lambda n:f'Block {n}',key='explorer_block')
    layers=[f'block{block}_conv{i}' for i in range(1,(2 if block<3 else 3)+1)]+[f'block{block}_pool']
    layer=st.selectbox('Layer',layers,index=len(layers)-2,key=f'explorer_layer_{block}')
    n=[64,128,256,512,512][block-1]
    side=256//(2**(block-1+(layer.endswith('_pool'))))
    c1,c2,c3=st.columns(3)
    c1.metric('Ukuran feature map',f'{side} × {side}')
    c2.metric('Jumlah channel',n)
    c3.metric('Status penelitian','Frozen' if block<5 else 'Fine-tuned')
    st.caption('Status mengikuti konfigurasi penelitian; bukan hasil audit bobot. Bobot ImageNet mungkin diunduh saat pertama kali digunakan.')
    key=(image_key,layer)
    if st.button('Bandingkan feature map',type='primary',key='explorer_run'):
        st.session_state.pop('feature_data',None)
        st.session_state.pop('feature_key',None)
        try:
            with st.spinner('Menghitung seluruh channel pada kedua model...'):
                st.session_state.feature_data=activation_pair(image,layer)
                st.session_state.feature_key=key
        except Exception as e:
            st.error(f'Feature map belum dapat dihitung: {e}')
    if st.session_state.get('feature_key')!=key:
        st.info('Tekan Bandingkan feature map untuk layer yang dipilih.')
        return
    a,b=st.session_state.feature_data
    if a.shape!=(side,side,n):
        st.error(f'Ukuran aktual {a.shape} tidak sesuai konfigurasi.')
        return
    mae,mx,close=stats(a,b)
    st.markdown('**Ringkasan seluruh tensor aktivasi**')
    st.caption(f'Ukuran aktual: {a.shape[0]} × {a.shape[1]} × {a.shape[2]} · MAE {mae:.6g} · maksimum |selisih| {mx:.6g}')
    if block<5:
        if close: st.success('Aktivasi sama atau sangat dekat pada seluruh channel layer ini untuk gambar ini. Konsisten dengan konfigurasi frozen.')
        else: st.warning('Aktivasi berbeda pada layer frozen. Periksa bobot awal, preprocessing dan konfigurasi model.')
    elif close:
        st.info('Aktivasi sama atau sangat dekat pada sampel ini. Hal ini tidak membuktikan bobot Block 5 tidak berubah.')
    else:
        st.success('Aktivasi berbeda setelah fine-tuning pada layer dan gambar ini. Perbedaan bukan bukti peningkatan akurasi.')
    st.caption('Toleransi kesamaan numerik: atol=1e-5, rtol=1e-5. Kesimpulan terbatas pada gambar dan layer terpilih.')
    mode=st.radio('Mode visualisasi',['Rata-rata seluruh channel','Galeri feature map','Satu channel'],horizontal=True,key='explorer_mode')
    if mode=='Rata-rata seluruh channel':
        st.subheader('Rata-rata aktivasi')
        st.caption('Setiap piksel merupakan rata-rata aktivasi dari seluruh channel. Difference Map adalah selisih absolut antara dua peta rata-rata, bukan rata-rata selisih seluruh channel.')
        panels(a.mean(axis=-1),b.mean(axis=-1))
    elif mode=='Satu channel':
        channel=st.number_input('Channel (indeks mulai 0)',min_value=0,max_value=n-1,value=0,step=1,key=f'explorer_channel_{block}')
        panels(a[:,:,int(channel)],b[:,:,int(channel)])
    else:
        count=st.selectbox('Jumlah channel',[4,8,16],index=1,key='explorer_count')
        ranking=st.selectbox('Urutkan berdasarkan',['Perubahan aktivasi terbesar','Aktivasi model final tertinggi','Indeks channel'],key='explorer_rank')
        if ranking=='Perubahan aktivasi terbesar':
            scores=np.mean(np.abs(b-a),axis=(0,1)); ids=np.argsort(-scores,kind='stable')[:count]
            if mx==0: st.caption('Seluruh selisih nol; urutan menggunakan indeks channel.')
        elif ranking=='Aktivasi model final tertinggi':
            ids=np.argsort(-np.mean(b,axis=(0,1)),kind='stable')[:count]
        else: ids=np.arange(count)
        lo=min(0.,float(a[:,:,ids].min()),float(b[:,:,ids].min())); hi=max(0.,float(a[:,:,ids].max()),float(b[:,:,ids].max()))
        peak=float(np.abs(b[:,:,ids]-a[:,:,ids]).max())
        st.caption(f'Skala bersama seluruh galeri: [{lo:.6g}, {hi:.6g}]. Skala Difference Map: [0, {peak:.6g}].')
        for ch in ids:
            st.markdown(f'**Channel {ch}** · MAE {stats(a[:,:,ch],b[:,:,ch])[0]:.6g}')
            for col,title,arr in zip(st.columns(3),['ImageNet','Model final','Difference Map'],[gray(a[:,:,ch],lo,hi),gray(b[:,:,ch],lo,hi),gray(np.abs(b[:,:,ch]-a[:,:,ch]),0,peak)]):
                with col: st.image(preview(arr,128),caption=title,width='stretch')
    st.caption('Feature map adalah aktivasi internal, bukan citra radiografi baru atau penanda lokasi fraktur. Tampilan diperbesar dengan nearest-neighbor tanpa menambah informasi.')
