# 验收媒体

- 左图为 NASA 宇航员 Eileen Collins，公共领域。取自 scikit-image 0.25.2 的 [astronaut.png](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/astronaut.png)。 [素材说明](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)
- 右图为 Stefan van der Walt 拍摄的 Chelsea，CC0。取自同一版本的 [chelsea.png](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/chelsea.png)。 [素材说明](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)
- `sample.jpg` 将两张图裁为各 480×480 像素并左右拼接。
- `sample.mp4` 使用这张拼图生成 3 秒无声中心缩放短片，960×480、20 FPS、H.264。用于验证视频预览、指定时间抽帧和后续检测。

```sh
ffmpeg -i sample.jpg -vf "zoompan=z='1+0.0015*on':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=60:s=960x480:fps=20" \
  -frames:v 60 -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart sample.mp4
```
