import generic from '../generic/index.js'
import {nativePlan} from '../../../core/camera-auto.js'

export default {
  source:'builtin',
  matches:({label})=>/facetime|isight|内[置建]|內[置建]|built[\s-]?in|integrated|macbook|surface camera front/i.test(label),
  formats:['1080x1920x30','1552x1552x30','1328x1760x30'],
  // 方和竖只要相机自己的画面，不接受从横画面里裁出来的。
  constraints:request=>request.width>request.height?generic.constraints(request):[nativePlan(request)]
}
