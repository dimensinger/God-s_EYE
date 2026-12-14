export default {
  source:'builtin',
  matches:({label})=>/facetime|isight|内[置建]|內[置建]|built[\s-]?in|integrated|macbook|surface camera front/i.test(label)
}
