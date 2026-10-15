import fs from 'fs';

const formula = "F F R R B L U' L U' D R' D D R D' B' D B D' B D B' D B D' B' F' D D F D F' D' F U' U D' R' D R D' R' D R S' D L D' L' D' B D F' D E' U R D R' D' R' B R R D' R' D' R D R' B' D'";

fetch('http://127.0.0.1:5057/api/analyze', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ formula, base: 'auto' })
}).then(res => res.json()).then(data => {
  fs.writeFileSync('backend_test_output.json', JSON.stringify(data, null, 2));
  console.log("Done");
}).catch(err => console.error(err));
