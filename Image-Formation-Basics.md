# 🧱 Image Formation Basics :contentReference[oaicite:0]{index=0}

Computer Vision begins with understanding how images are captured and represented. Here are the essentials:

---

## 1. How an Image is Captured

At its core, a digital image is a grid of light measurements captured by a camera sensor.

- A camera lens focuses light rays onto an image sensor (e.g., CMOS or CCD).  
- Each small element on this sensor is called a **pixel** (picture element).  
- Each pixel measures the light **intensity** that hits it during exposure.  

This process produces a 2D matrix of brightness values.

---

## 2. Grayscale Image Formation

A grayscale image records only light intensity—no colour. Each pixel value ranges from **0** (black) to **255** (white), with intermediate values representing shades of grey.

**Example (3×3 grayscale image matrix):**
```text
[ [ 34, 120, 200 ],
  [ 45, 180, 210 ],
  [ 90, 100, 255 ] ]

<html>
<body>
<!--StartFragment--><h2 data-start="945" data-end="979">3. Colour Image Formation (RGB)</h2>
<p data-start="981" data-end="1044">Colour images are created by capturing three separate channels:</p>
<ul data-start="1046" data-end="1096">
<li data-start="1046" data-end="1061">
<p data-start="1048" data-end="1061"><strong data-start="1048" data-end="1053">R</strong> = Red</p>
</li>
<li data-start="1062" data-end="1079">
<p data-start="1064" data-end="1079"><strong data-start="1064" data-end="1069">G</strong> = Green</p>
</li>
<li data-start="1080" data-end="1096">
<p data-start="1082" data-end="1096"><strong data-start="1082" data-end="1087">B</strong> = Blue</p>
</li>
</ul>
<p data-start="1098" data-end="1215">Each channel is a separate grayscale matrix (values 0–255). Stacking these three matrices yields a full-colour image.</p>
<blockquote data-start="1217" data-end="1324">
<p data-start="1219" data-end="1288"><strong data-start="1219" data-end="1246">Example (single pixel):</strong><br data-start="1246" data-end="1249">
Red: 120<br data-start="1259" data-end="1262">
Green: 80<br data-start="1273" data-end="1276">
Blue: 20</p>
<p data-start="1293" data-end="1324">This produces a brownish pixel.</p>
</blockquote>
<hr data-start="1326" data-end="1329">
<h2 data-start="1331" data-end="1381">4. Other Image Formats (You’ll encounter later)</h2>
<ul data-start="1383" data-end="1594">
<li data-start="1383" data-end="1462">
<p data-start="1385" data-end="1462"><strong data-start="1385" data-end="1392">HSV</strong> (Hue, Saturation, Value): Often better for colour-based processing.</p>
</li>
<li data-start="1463" data-end="1518">
<p data-start="1465" data-end="1518"><strong data-start="1465" data-end="1478">Grayscale</strong>: Simplified for low-complexity tasks.</p>
</li>
<li data-start="1519" data-end="1594">
<p data-start="1521" data-end="1594"><strong data-start="1521" data-end="1535">YCrCb, Lab</strong>: Used in broadcasting and professional vision pipelines.</p>
</li>
</ul>
<hr data-start="1596" data-end="1599">
<h2 data-start="1601" data-end="1614">🔄 Summary</h2>
<div class="_tableContainer_16hzy_1"><div tabindex="-1" class="_tableWrapper_16hzy_14 group flex w-fit flex-col-reverse">
Term | Description
-- | --
Pixel | Smallest unit of an image
Grayscale | 2D matrix of brightness values
RGB Image | Stack of three grayscale matrices (R, G, B)
Sensor | Hardware that captures light and converts it to data
Resolution | Image size in pixels (e.g., 1920×1080)

</div></div><!--EndFragment-->
</body>
</html>
